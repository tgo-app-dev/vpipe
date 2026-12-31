#include "generative-models/minimax-h3/metal-minimax-h3-transformer.h"
#include "common/memory-owner.h"
#include "generative-models/minimax-h3/minimax-h3-scheduler.h"
#include "generative-models/minimax-h3/minimax-h3-stream-kv.h"
#include "generative-models/minimax-h3/minimax-h3-video-attention.h"

#include "common/flex-data.h"
#include "common/temp-root.h"
#include "common/vpipe-format.h"
#include "generative-models/llama3/metal-llama-weights.h"
#include "generative-models/shared/riffle-rows.h"
#include "generative-models/shared/comfy-checkpoint.h"
#include "generative-models/shared/stream-sizing.h"
#include "generative-models/shared/streamed-refill.h"
#include "generative-models/shared/kernel-autotune.h"
#include "generative-models/shared/mma-tile.h"
#include "generative-models/shared/tuned-answers.h"
#include "generative-models/shared/dit-gpu-progress.h"
#include "generative-models/weight-set.h"
#include "interfaces/session-context-intf.h"
#include "interfaces/session-services-intf.h"
#include "generative-models/generative-model-manager.h"

#include <algorithm>
#include <chrono>
#include <future>
#include <map>
#include <set>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <CommonCrypto/CommonDigest.h>
#include <cctype>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

namespace vpipe {
namespace genai {

using metal_compute::CommandStream;
using metal_compute::ComputeEncoder;
using metal_compute::MetalCompute;
using metal_compute::SharedBuffer;
namespace h3 = vpipe::genai::minimax_h3;

namespace {

using H3Route = MetalMiniMaxH3Transformer::GemmRoute;

// Which routes DEQUANTIZE the whole [N, K] weight into a dense bf16
// buffer and then run a matmul2d tile on it, as against the steel qmm
// routes that walk the quantized weight inline. Three places care --
// which arms the tuner keeps, whether a route's cost has an
// M-independent half, and whether a split-K is even possible -- and they
// have to agree, so they ask here.
bool
route_is_mma_(H3Route r)
{
  return r == H3Route::kMma128 || r == H3Route::kMma128x256 ||
         r == H3Route::kMma128x256Tn2;
}

// The tuner's row floors, and the ceiling they imply.
//
// kFlatTuneRows is about filling the machine and is generous for that:
// the grid is two-dimensional and N alone already supplies 42 tiles at
// the narrowest projection here. kMmaTuneRows is where the dequant has
// fallen to a few percent of the call -- see route_tune_rows_ for the
// ladder that was measured to land on it.
constexpr int kFlatTuneRows = 1024;
constexpr int kMmaTuneRows  = 4096;

// How far behind the leader a candidate may measure on the warm pass and
// still be timed properly. See the note in tune_qmm_ for why it is this
// loose -- the warm pass separates hopeless from plausible and nothing
// finer.
constexpr double kPruneKeep = 0.6;

// VPIPE_H3_TUNE_ROWS overrides both floors. Read at LOAD and kept on the
// model rather than in a process-wide static: a static would be fixed by
// whichever model in the process ran first, which is exactly the ordering
// a test cannot control.
int
tune_rows_override_()
{
  const char* e = std::getenv("VPIPE_H3_TUNE_ROWS");
  return e != nullptr ? std::atoi(e) : 0;
}

// The most rows any route asks to be timed over, in whole 128-row tiles.
//
// This is a CEILING on the measurement, and that makes it the natural
// cache key. tune_qmm_ times at min(M, ceiling), so two geometries at or
// above it run a LITERALLY IDENTICAL measurement -- same rows, same
// shapes, same candidates -- and keying the cache on the caller's own M
// made the second one pay for the first one's answer again. At the
// production geometry that was 16.5 s per distinct sequence length, for
// a result that could not differ.
//
// Below the ceiling the row count really is the caller's, so min() gives
// an exact key there and a shared one above.
int
tune_ceiling_()
{
  const int o = tune_rows_override_();
  const int m = o > 0 ? o : kMmaTuneRows;
  return ((m + 127) / 128) * 128;
}

// Namespace for this class's derived-tensor cache keys. A WeightSet is
// shared by everything reading one checkpoint, so the key has to name
// the transform, not just the tensor it came from.
constexpr const char* kKey = "minimax-h3-dit/bf16|";

// The Comfy-Org single-file DiT keeps the transformer config under
// this `__metadata__` key -- its presence is also what identifies
// the file as that conversion, and therefore as flat-qkv.
constexpr const char* kComfyKey = "config";

inline std::uint16_t
f32_to_bf16_(float f)
{
  std::uint32_t u;
  std::memcpy(&u, &f, 4);
  return (std::uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

inline float
bf16_to_f32_(std::uint16_t h)
{
  const std::uint32_t u = (std::uint32_t)h << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

// A checkpoint tensor as bf16, converted straight out of the source
// bytes. Deliberately NOT via an f32 staging vector: the largest tensor
// here is the 500 MB AdaLN projection, so the intermediate would be the
// peak.
SharedBuffer
to_bf16_(const MetalLlamaWeights& wts, MetalCompute* mc, const std::string& nm)
{
  const auto* info = wts.info(nm);
  if (info == nullptr || info->shape.empty()) { return {}; }
  std::size_t n = 1;
  for (auto d : info->shape) { n *= (std::size_t)d; }
  // FP8, plain or scaled (or U8 codes a comfy_quant record calls FP8), or
  // ComfyUI's int8 (I8, its rotation undone): decoded whole, scale
  // applied, to the bits a dense conversion of the file holds. A U8 or I8
  // tensor no record claims fails here, as it should.
  if (fp8::format_of(info->dtype) != fp8::Format::kNone ||
      info->dtype == "U8" || info->dtype == "I8") {
    // A nibble format's values are twice its bytes.
    n = fp8::logical_numel(wts, nm);
    SharedBuffer out = mc->make_shared_buffer(n * 2);
    if (out.empty() ||
        !fp8::decode_tensor_bf16(
            wts, nm, static_cast<std::uint16_t*>(out.contents()), n,
            nullptr)) {
      return {};
    }
    return out;
  }
  SharedBuffer raw = wts.load(nm, mc);
  if (raw.empty()) { return {}; }
  if (info->dtype == "BF16") { return raw; }
  SharedBuffer out = mc->make_shared_buffer(n * 2);
  if (out.empty()) { return {}; }
  auto* d = static_cast<std::uint16_t*>(out.contents());
  if (info->dtype == "F32") {
    const auto* s = static_cast<const float*>(raw.contents());
    for (std::size_t i = 0; i < n; ++i) { d[i] = f32_to_bf16_(s[i]); }
  } else if (info->dtype == "F16") {
    const auto* s = static_cast<const _Float16*>(raw.contents());
    for (std::size_t i = 0; i < n; ++i) { d[i] = f32_to_bf16_((float)s[i]); }
  } else {
    return {};
  }
  return out;
}

// A Draw Things i8x weight's row scales (`<stem>.i8x_scales`, the
// store's element type) widened to the f32 the token GEMM reads.
SharedBuffer
i8x_scales_f32_(const MetalLlamaWeights& wts, MetalCompute* mc,
                const std::string& nm)
{
  const auto* info = wts.info(nm);
  if (info == nullptr || info->shape.size() != 1) { return {}; }
  const std::size_t n = (std::size_t)info->shape[0];
  SharedBuffer raw = wts.load(nm, mc);
  SharedBuffer out = mc->make_shared_buffer(n * 4);
  if (raw.empty() || out.empty()) { return {}; }
  auto* d = static_cast<float*>(out.contents());
  if (info->dtype == "F32") {
    std::memcpy(d, raw.contents(), n * 4);
  } else if (info->dtype == "F16") {
    const auto* sp = static_cast<const _Float16*>(raw.contents());
    for (std::size_t i = 0; i < n; ++i) { d[i] = (float)sp[i]; }
  } else {
    return {};
  }
  return out;
}

// A checkpoint tensor read straight to a host f32 vector. The timestep
// MLP runs on the host in f32 (see time_embed_), so its four tensors are
// CONSUMED by this conversion -- hence read(), not tensor(): caching
// them would keep a second copy of the bytes alive next to the vector.
bool
to_host_f32_(WeightSet& ws, MetalCompute* mc, const std::string& nm,
             std::vector<float>& out)
{
  const auto* info = ws.src().info(nm);
  if (info == nullptr) { return false; }
  // A 0-d tensor (a kohya `.alpha`) is one value.
  std::size_t n = 1;
  for (auto d : info->shape) { n *= (std::size_t)d; }
  if (fp8::format_of(info->dtype) != fp8::Format::kNone ||
      info->dtype == "U8" || info->dtype == "I8") {
    n = fp8::logical_numel(ws.src(), nm);
    out.resize(n);
    return fp8::decode_tensor_f32(ws.src(), nm, out.data(), n, nullptr);
  }
  SharedBuffer raw = ws.read(nm, mc, WeightSet::Residency::Copied);
  if (raw.empty()) { return false; }
  out.resize(n);
  if (info->dtype == "F32") {
    std::memcpy(out.data(), raw.contents(), n * 4);
  } else if (info->dtype == "BF16") {
    const auto* s = static_cast<const std::uint16_t*>(raw.contents());
    for (std::size_t i = 0; i < n; ++i) { out[i] = bf16_to_f32_(s[i]); }
  } else if (info->dtype == "F16") {
    const auto* s = static_cast<const _Float16*>(raw.contents());
    for (std::size_t i = 0; i < n; ++i) { out[i] = (float)s[i]; }
  } else {
    return false;
  }
  return true;
}

// One scalar tensor as f32 (a kohya `alpha`). Empty when it is not a
// scalar this can read; the caller then treats the module as
std::string
blk_(const char* prefix, int i, const char* rest)
{
  return std::string(prefix) + std::to_string(i) + "." + rest;
}

std::string
lower_(std::string v)
{
  for (char& c : v) { c = (char)std::tolower((unsigned char)c); }
  return v;
}

// Does the FILENAME of `file` carry `needle`? The partition is spelled
// in the name and nowhere else in a repack, so this is how a resolved
// component is checked against the partition that was asked for.
// Case-insensitive, and the DIRECTORY is excluded on purpose: a
// `.../Ref2VA/` parent says nothing about which file was picked out of
// it.
bool
filename_has_(const std::string& file, const std::string& needle)
{
  if (needle.empty()) { return true; }
  const std::string nm = lower_(std::filesystem::path(file).filename()
                                    .string());
  return nm.find(lower_(needle)) != std::string::npos;
}

}  // namespace

// ---- config ----------------------------------------------------------

std::string
MetalMiniMaxH3Transformer::partition_of(const std::string& path,
                                       const std::string& hint)
{
  namespace fs = std::filesystem;
  // A hint from the models DB is authoritative -- see the header. Two
  // records can share one directory exactly so that probing it cannot
  // answer, which is the case this exists for.
  if (!hint.empty()) { return hint; }
  const std::string dit = resolve_dit_dir(path, hint);
  auto lower = [](std::string v) {
    for (char& c : v) { c = (char)std::tolower((unsigned char)c); }
    return v;
  };
  // A repack says it in the filename and nowhere else -- the config it
  // embeds is identical for both. `pruned` is a different MODEL, not a
  // partition, so it is not answered for.
  if (!dit.empty() && !fs::is_directory(fs::path(dit))) {
    const std::string nm = lower(fs::path(dit).filename().string());
    if (nm.find("pruned") != std::string::npos) { return {}; }
    if (nm.find("fl2va") != std::string::npos)  { return "fl2va"; }
    if (nm.find("ref2va") != std::string::npos) { return "ref2va"; }
    return {};
  }
  // A DERIVED checkpoint -- model-quantize's output -- is a directory of
  // shards, so the filename that carried the partition is gone. The
  // producer records it in the config it writes, for the same reason it
  // records `qkv_per_head`: the two partitions are byte-identical in
  // every other respect, so an output that does not SAY which one it is
  // runs the wrong task at full cost and conditions on nothing.
  if (!dit.empty() && fs::is_directory(fs::path(dit))) {
    std::ifstream in(fs::path(dit) / "config.json");
    if (in) {
      try {
        FlexData fd = FlexData::from_json(in);
        if (fd.is_object() &&
            fd.as_object().contains(kPartitionKey)) {
          const FlexData v = fd.as_object().at(kPartitionKey);
          if (v.is_string()) { return std::string(v.as_string()); }
        }
      } catch (...) {
        // Fall through to the manifest walk below.
      }
    }
  }
  // The diffusers pipeline at the repository root says it by PLACE:
  // `transformer/` is FL2VA's DiT and `transformer_ref/` Ref2VA's. Its
  // manifest names no partition, because it is both.
  if (!dit.empty()) {
    const std::string pp = minimax_h3::diffusers_pipeline_partition(dit);
    if (!pp.empty()) { return pp; }
  }
  // A diffusers checkout says it in the pipeline manifest, which sits
  // beside the transformer directory (the partition root).
  fs::path base(dit.empty() ? path : dit);
  for (int up = 0; up < 3 && !base.empty(); ++up) {
    const fs::path mi = base / "model_index.json";
    std::error_code ec;
    if (fs::exists(mi, ec)) {
      std::ifstream in(mi);
      if (in) {
        try {
          FlexData fd = FlexData::from_json(in);
          if (fd.is_object() && fd.as_object().contains("_minimax_h3")) {
            FlexData mm = fd.as_object().at("_minimax_h3");
            if (mm.is_object() && mm.as_object().contains("partition")) {
              return std::string(mm.as_object().at("partition").as_string());
            }
          }
        } catch (...) {
          return {};
        }
      }
      return {};
    }
    base = base.parent_path();
  }
  return {};
}

std::string
MetalMiniMaxH3Transformer::partition_of_model_type(
    const std::string& model_type)
{
  // A partition's DiT fetched apart (its "-dit" record) shares the repo
  // root with the other's: its type alone says which DiT it is.
  if (model_type == "minimax-h3-fl2va" ||
      model_type == "minimax-h3-fl2va-dit") {
    return "fl2va";
  }
  if (model_type == "minimax-h3-ref2va" ||
      model_type == "minimax-h3-ref2va-dit") {
    return "ref2va";
  }
  return {};
}

std::string
MetalMiniMaxH3Transformer::resolve_dit_dir(const std::string& path,
                                          const std::string& partition)
{
  namespace fs = std::filesystem;
  fs::path p(path);
  // A Comfy-Org single-file DiT, named either directly or through the
  // repo root / diffusion_models subdir. Probed FIRST so a repo that is
  // both (a Comfy-Org checkout inside a diffusers tree) resolves to the
  // self-describing file rather than to a config.json that would not
  // describe those bytes' qkv grouping.
  {
    // The asked-for partition, ALONE. The historical `fl2va` preference
    // stays for a caller that asks for nothing, so every graph written
    // before Ref2VA existed keeps resolving the way it did.
    //
    // It must not trail an explicit partition as a fallback, and the
    // check below is the other half of that: resolve_component RANKS by
    // `prefer` but still accepts a file matching none of it, so a repack
    // carrying only the OTHER half answers with it. Those bytes load
    // cleanly -- the two partitions share every name and shape -- and
    // condition on the wrong task, which is the failure this whole
    // partition argument exists to prevent. Resolving to nothing instead
    // fails at load with a missing-config error.
    const std::vector<std::string> prefer =
        partition.empty() ? std::vector<std::string>{"fl2va"}
                          : std::vector<std::string>{partition};
    const std::string f = comfy::resolve_component(path, "diffusion_models",
                                                   kComfyKey, prefer);
    if (!f.empty() && (partition.empty() || filename_has_(f, partition))) {
      return f;
    }
  }
  if (!fs::is_directory(p)) { return path; }
  // A QUANTIZED repack: model-quantize keeps the repack's role subdirs and
  // writes the component it quantized as a directory checkpoint inside its
  // own, so `diffusion_models/` holds config.json + shards rather than one
  // .safetensors. Probed after the repack file (a source repo has no
  // config.json there, so the two never both match) and before the
  // diffusers spellings below.
  if (fs::exists(p / "diffusion_models" / "config.json")) {
    return (p / "diffusion_models").string();
  }
  if (fs::exists(p / "config.json") && !fs::exists(p / "transformer")) {
    return p.string();                       // already the transformer dir
  }
  // The diffusers pipeline at the repository root holds BOTH DiTs
  // (minimax-h3-diffusers-layout.h), so its `transformer/` is FL2VA's and
  // not the answer for every partition: taken as "a partition root" it
  // handed a Ref2VA graph the FL2VA weights, which load, run at full
  // cost and condition on nothing. Such a root is answered below, after
  // the released partitions.
  const bool pipeline_root =
      minimax_h3::is_diffusers_pipeline_root(p.string());
  if (!pipeline_root && fs::exists(p / "transformer" / "config.json")) {
    return (p / "transformer").string();     // a partition root
  }
  // A repository root: the pipeline lives one level down in a partition
  // subdirectory, and MiniMaxAI publishes BOTH -- `FL2VA/` and `Ref2VA/`
  // are each a complete pipeline, distinguished by nothing but the
  // directory name and their own model_index.json (the transformer
  // configs are byte-identical).
  //
  // So `partition` picks, and neither is a fallback for the other: a
  // repo holding only the one that was not asked for resolves to nothing
  // and fails at load with a missing-config error, rather than running
  // the wrong task at full cost. A caller that asks for nothing PREFERS
  // the historical FL2VA and settles for whatever single partition the
  // checkout has.
  {
    const std::string want = lower_(partition);
    for (const char* part : {"FL2VA", "Ref2VA"}) {
      // Told: that one only. A checkout holding just the other half
      // resolves to nothing, which fails at load, where answering with
      // it would run the wrong task at full cost.
      if (!want.empty() && want != lower_(part)) { continue; }
      const fs::path sub = p / part / "transformer";
      if (fs::exists(sub / "config.json")) { return sub.string(); }
    }
    // Untold, the loop above has already preferred FL2VA and fallen
    // back to Ref2VA -- "whatever this checkout is" -- which is what the
    // repack path does with the same question, and what keeps a graph
    // written before Ref2VA existed resolving as it did.
  }
  // The diffusers pipeline's own DiTs, LAST: a checkout that also holds
  // the released partition has just answered with it (the same weights,
  // under the names every other layout here was verified against). Told,
  // the partition's directory only; untold, FL2VA's, as above.
  if (pipeline_root) {
    const std::string d = minimax_h3::diffusers_pipeline_dit(p.string(),
                                                             partition);
    if (!d.empty()) { return d; }
  }
  return path;
}

MetalMiniMaxH3Transformer::GenerationParams
MetalMiniMaxH3Transformer::GenerationParams::from_flex(const FlexData& fd,
                                                       std::string* err)
{
  GenerationParams p;
  if (!fd.is_object()) {
    if (err != nullptr) { *err = "not a JSON object; using the defaults"; }
    return p;
  }
  auto o = fd.as_object();
  if (o.contains("video_shift")) {
    p.video_shift = o.at("video_shift").as_real(p.video_shift);
  }
  if (o.contains("audio_shift")) {
    p.audio_shift = o.at("audio_shift").as_real(p.audio_shift);
  }
  if (o.contains("condition_timestep")) {
    p.condition_timestep =
        o.at("condition_timestep").as_real(p.condition_timestep);
  }
  if (o.contains("condition_audio_timestep")) {
    p.condition_audio_timestep =
        o.at("condition_audio_timestep").as_real(p.condition_audio_timestep);
  }
  if (o.contains("min_generation_area")) {
    p.min_generation_area =
        std::max<std::int64_t>(0, o.at("min_generation_area").as_int(0));
  }
  if (o.contains("audio_seconds")) {
    p.audio_seconds = o.at("audio_seconds").as_real(p.audio_seconds);
  }
  if (o.contains("audio")) {
    const FlexData a = o.at("audio");
    p.silent_audio = a.is_string() && a.as_string() == "silent";
  }
  if (o.contains("all_modes_trained")) {
    p.all_modes_trained = o.at("all_modes_trained").as_bool(false) ? 1 : 0;
  }
  if (o.contains("refine_start_sigma")) {
    p.refine_start_sigma =
        o.at("refine_start_sigma").as_real(p.refine_start_sigma);
  }
  if (o.contains("refine_shift")) {
    p.refine_shift = o.at("refine_shift").as_real(p.refine_shift);
  }
  if (o.contains("video_attention")) {
    std::string why;
    if (!minimax_h3::VideoAttention::from_flex(o.at("video_attention"),
                                               &p.video_attention, &why) &&
        err != nullptr) {
      *err = why + "; the clip attends densely";
    }
  }
  if (o.contains("two_stage_mode")) {
    const std::string m(o.at("two_stage_mode").as_string(""));
    std::vector<double> raw;
    int split = 0;
    if (m.empty() || ultraframe_grid(m, &raw, &split)) {
      p.two_stage_mode = m;
    } else if (err != nullptr) {
      *err = fmt("two_stage_mode '{}' is not fast, cinema or draft; the "
                 "adapter's own runs", m)();
    }
  }
  // The video's sigmas as run -- and the audio's, when given apart: an
  // array of numbers, or the string a graph writes. A list that is not a
  // schedule is said and dropped -- the model's own grid runs (or, the
  // audio's, its mapping of the video's) -- never half-taken.
  for (const char* key : {"sigmas", "audio_sigmas"}) {
    if (!o.contains(key)) { continue; }
    std::vector<double>& out =
        std::string_view(key) == "sigmas" ? p.sigmas : p.audio_sigmas;
    const FlexData& sg = o.at(key);
    std::string why;
    bool ok = true;
    if (sg.is_string()) {
      ok = MiniMaxH3Scheduler::parse_sigmas(sg.as_string(""), &out, &why);
    } else if (sg.is_array()) {
      const auto a = sg.as_array();
      for (std::size_t i = 0; ok && i < a.size(); ++i) {
        const FlexData e = a[i];
        if (!e.is_real() && !e.is_int() && !e.is_uint()) {
          ok = false;
          why = fmt("entry {} is not a number", i)();
        } else {
          out.push_back(e.as_real(0.0));
        }
      }
      ok = ok && MiniMaxH3Scheduler::sigmas_ok(out, &why);
    } else if (!sg.is_null()) {
      ok = false;
      why = "not a list of numbers";
    }
    if (!ok) {
      out.clear();
      if (err != nullptr) {
        *err = fmt("{}: {}; the model's own grid runs", key, why)();
      }
    }
  }
  if (p.refine_start_sigma > 1.0 || p.refine_start_sigma == 0.0) {
    if (err != nullptr) {
      *err = fmt("refine_start_sigma {} is not in (0, 1]; the release's "
                 "grid runs", p.refine_start_sigma)();
    }
    p.refine_start_sigma = -1.0;
  }
  if (!(p.refine_shift > 0.0)) { p.refine_shift = 6.0; }
  // A shift multiplies the schedule, so a non-positive one collapses it
  // to a single sigma and generates noise. The timesteps are levels in
  // t = 1 - sigma and live in [0, 1].
  if (!(p.video_shift > 0.0)) { p.video_shift = 12.0; }
  if (!(p.audio_shift > 0.0)) { p.audio_shift = 3.0; }
  auto clamp01 = [](double v) {
    return v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v);
  };
  p.condition_timestep = clamp01(p.condition_timestep);
  p.condition_audio_timestep = clamp01(p.condition_audio_timestep);
  if (p.audio_seconds < 0.0) { p.audio_seconds = 0.0; }
  return p;
}

int
MetalMiniMaxH3Transformer::GenerationParams::audio_latents(int num_frames,
                                                           double fps) const
{
  if (audio_seconds > 0.0) {
    return (int)(audio_seconds * (double)minimax_h3::kAudioLatentsPerSecond +
                 0.5);
  }
  return minimax_h3::audio_latent_num_frames(num_frames, fps);
}

bool
MetalMiniMaxH3Transformer::config_from_json(const std::string& dit_dir,
                                            Config& out, std::string* err,
                                            const std::string& partition)
{
  namespace fs = std::filesystem;
  auto fail = [&](std::string m) {
    if (err != nullptr) { *err = std::move(m); }
    return false;
  };
  fs::path p(resolve_dit_dir(dit_dir, partition));
  // Record WHICH partition this config describes, so the load() that
  // follows resolves the same file this was read from. Without it a
  // caller could read a Ref2VA config and then load the FL2VA weights
  // out of the same directory -- the configs are byte-identical, so
  // nothing downstream would notice.
  out.partition =
      partition.empty() ? partition_of(p.string()) : partition;
  const bool is_comfy = comfy::is_component(p.string(), kComfyKey);
  // The diffusers layout (minimax-h3-diffusers-layout.h): its assembled
  // qkv is FLAT, whatever a config says about grouping.
  bool diffusers = false;
  // HyperFlow H3 Flash (Config::flash), read off a single file below.
  bool flash = false;
  std::vector<int> dropped;
  FlexData cfg;
  // ---- the Comfy-Org single file -------------------------------------
  // No config.json: the whole transformer config is a JSON string in the
  // safetensors `__metadata__`, under "config" -> "transformer". The
  // fields are the diffusers ones verbatim, so only the ENVELOPE differs
  // -- and the qkv grouping, which is why this branch exists at all.
  if (is_comfy) {
    FlexData md;
    std::string cerr;
    if (!comfy::metadata_json(p.string(), kComfyKey, md, &cerr)) {
      return fail(cerr);
    }
    if (!md.is_object() || !md.as_object().contains("transformer")) {
      return fail(p.string() + ": __metadata__ config has no 'transformer'");
    }
    cfg = md.as_object().at("transformer");
    if (!cfg.is_object()) {
      return fail(p.string() + ": 'transformer' is not an object");
    }
    // `image_model` is Comfy-Org's own architecture tag and stands in
    // for the diffusers `_class_name` this file does not carry. Refusing
    // an unknown one matters more here than in the directory case: a
    // sibling Comfy-Org repo has the same layout and the same metadata
    // key shape, so without this a Wan file would parse into an H3
    // config and load into the wrong model.
    // at() returns a FlexData BY VALUE and as_string() is a view into
    // it, so the entry has to be bound to a local first.
    auto co = cfg.as_object();
    const FlexData im_fd =
        co.contains("image_model") ? co.at("image_model") : FlexData();
    const std::string im(im_fd.as_string(""));
    if (im != "minimax_h3") {
      return fail("not a minimax_h3 checkpoint (image_model=" + im + ")");
    }
  } else if (fs::is_regular_file(p) &&
             (lower_(p.extension().string()) == ".safetensors" ||
              lower_(p.extension().string()) == ".ckpt")) {
    // ---- a single file with no config --------------------------------
    // lightx2v's FP8 turbo DiT (the diffusers layout), a Draw Things
    // checkpoint (`.ckpt`, presented under the release's own names with
    // qkv_proj fused per head -- shared/drawthings-store.h), or a DiT
    // ComfyUI saved (H3's names under its `model.diffusion_model.`, the
    // qkv flat -- minimax-h3-diffusers-layout.h): the H3 architecture's
    // dimensions are read off the tensors, and everything the tensors
    // cannot say (patch, rope, eps) keeps the architecture's defaults.
    auto w = MetalLlamaWeights::open_model(p.string());
    if (!w.has_value()) { return fail("cannot open " + p.string()); }
    const bool split = w->has("blocks.0.attn.qkv_proj.q.weight");
    // ComfyUI's own: under its model prefix (a DiT ComfyUI saved), or
    // BARE but in its PRUNED form -- an `adaln_t_table` exists only in
    // ComfyUI's curve-form model (Comfy-Org's official pruned files carry
    // no prefix and no metadata). Either way its qkv is ComfyUI's FLAT
    // order -- MEASURED on Comfy-Org's minimax_h3_fl2va_pruned_int8_
    // convrot: per-row scale R^2 0.140 / 0.037 / 0.207 grouped flat
    // against 0.001 / 0.001 / 0.004 per head (blocks 0 / 25 / 49).
    //
    // HyperFlow H3 Flash's ComfyUI file is bare too: H3's names, its qkv
    // flat, and a timestep embedder for the ENDPOINT beside the base one
    // -- no other H3 checkpoint carries that as base weights (a flow-map
    // ADAPTER carries it as factors). Its block 0 may be low-rank: its
    // q / k / v then come as `q_proj` / `k_proj` / `v_proj` pairs.
    flash = !split && w->has("endpoint_time_embedder.proj_in.weight") &&
            w->has("blocks.0.norm1.weight");
    const bool lr0 = w->has("blocks.0.attn.q_proj.down.weight");
    const bool comfy_saved =
        !split && (minimax_h3::is_comfy_saved_dit_file(p.string()) || flash ||
                   (w->has("adaln_t_table") &&
                    w->has("blocks.0.attn.qkv_proj.weight")));
    const bool fused =
        !split &&
        (lower_(p.extension().string()) == ".ckpt" || comfy_saved) &&
        (w->has("blocks.0.attn.qkv_proj.weight") || (flash && lr0));
    if (!split && !fused) {
      return fail(p.string() + " is neither a Comfy-Org H3 component, an "
                               "H3 DiT ComfyUI saved, nor one in the "
                               "diffusers naming");
    }
    auto dim = [&](const std::string& n, int axis) -> long {
      const auto* ti = w->info(n);
      if (ti == nullptr || (int)ti->shape.size() <= axis) { return -1; }
      long v = (long)ti->shape[(std::size_t)axis];
      // A W4A8 or NVFP4 weight's codes are nibbles, two a byte: its
      // logical width is twice the stored one (the scales beside it say
      // so).
      if (axis == 1 && ti->shape.size() == 2 && ti->shape[0] > 0 &&
          (ti->dtype == "I8" || ti->dtype == "U8")) {
        const std::size_t ln = fp8::logical_numel(*w, n);
        if (ln > 0) { v = (long)(ln / (std::size_t)ti->shape[0]); }
      }
      return v;
    };
    auto count = [&](const std::string& pre) {
      int n = 0;
      while (w->has(pre + std::to_string(n) + ".norm1.weight")) { ++n; }
      return n;
    };
    const long hidden = dim("condition_proj.weight", 0);
    const long vin = dim("video_patch_proj.weight", 1);
    if (hidden <= 0 || vin <= 0 || vin % 4 != 0) {
      return fail(p.string() + ": cannot read the H3 dimensions off it");
    }
    // ComfyUI's PRUNED form has no timestep MLP: the AdaLN input is the
    // width of its `adaln_t_table` (Config::curve_grid). The MLP's two
    // other widths are then the architecture's, and nothing reads them.
    const long grid = dim("adaln_t_table", 0);
    const long tdim = grid > 0 ? dim("adaln_t_table", 1)
                               : dim("time_embedder.proj_out.weight", 0);
    if (grid > 0 && dim("blocks.0.adaln_proj.linear.weight", 1) != tdim) {
      return fail(p.string() + ": its AdaLN projections do not read its "
                               "adaln_t_table's width");
    }
    auto or_def = [](long v, long d) { return v > 0 ? v : d; };
    // A low-rank block 0 (Flash) states the widths on its factors: the
    // q up's rows are the inner width, fc2's down reads the FFN's.
    const long heads =
        w->has("blocks.0.attn.qkv_proj.weight") || split
            ? (split ? dim("blocks.0.attn.qkv_proj.q.weight", 0) / 128
                     : dim("blocks.0.attn.qkv_proj.weight", 0) / (3 * 128))
            : dim("blocks.0.attn.q_proj.up.weight", 0) / 128;
    const long ffn = w->has("blocks.0.mlp.fc2.weight")
                         ? dim("blocks.0.mlp.fc2.weight", 1)
                         : dim("blocks.0.mlp.fc2.down.weight", 1);
    if (flash) {
      // `hyperflow` metadata: which of the release's blocks were left
      // out, so a kept block's release index is known (src_layer). A
      // file without it renumbered nothing an adapter could tell.
      FlexData md;
      if (comfy::metadata_json(p.string(), "hyperflow", md) &&
          md.is_object() && md.as_object().contains("dropped_blocks")) {
        const FlexData db = md.as_object().at("dropped_blocks");
        for (const auto& v : db.as_array()) {
          dropped.push_back((int)v.as_int(-1));
        }
        std::sort(dropped.begin(), dropped.end());
        dropped.erase(std::unique(dropped.begin(), dropped.end()),
                      dropped.end());
        // Each one of the release's: under the kept count plus those
        // left out (src_layer / kept_layer walk them in order).
        const long total = count("blocks.") + (long)dropped.size();
        if (!dropped.empty() &&
            (dropped.front() < 0 || dropped.back() >= total)) {
          return fail(p.string() + ": its `hyperflow` metadata's "
                                   "dropped_blocks are not block indices");
        }
      }
    }
    cfg = FlexData::from_json(fmt(
        "{{\"hidden_size\": {}, \"num_attention_heads\": {}, "
        "\"num_layers\": {}, \"token_refiner_num_layers\": {}, "
        "\"ffn_hidden_size\": {}, \"latents_dim\": {}, "
        "\"audio_latents_dim\": {}, \"text_dim\": {}, "
        "\"timestep_input_dim\": {}, \"time_embed_hidden_size\": {}, "
        "\"time_embed_dim\": {}, \"adaln_curve_grid\": {}}}",
        hidden, heads,
        count("blocks."), count("token_refiner.blocks."),
        ffn, vin / 4,
        dim("audio_patch_proj.weight", 1), dim("condition_proj.weight", 1),
        or_def(dim("time_embedder.proj_in.weight", 1), 256),
        or_def(dim("time_embedder.proj_in.weight", 0), hidden),
        tdim, grid > 0 ? grid : 0)());
    // The diffusers layout's assembled qkv is FLAT, and so is ComfyUI's
    // own; the Draw Things one is gathered per head, as released.
    diffusers = split || comfy_saved;
  } else {
    if (fs::is_directory(p)) { p = p / "config.json"; }
    std::ifstream f(p);
    if (!f) { return fail("cannot open " + p.string()); }
    try {
      cfg = FlexData::from_json(f);
    } catch (...) {
      return fail("cannot parse " + p.string());
    }
    if (!cfg.is_object()) {
      return fail(p.string() + " is not a JSON object");
    }
    auto co = cfg.as_object();
    const FlexData cls_fd =
        co.contains("_class_name") ? co.at("_class_name") : FlexData();
    const std::string cls(cls_fd.as_string(""));
    if (cls == "MiniMaxH3Transformer3DModel") {
      // The diffusers config: the same model under diffusers' own key
      // names, which are moved onto the native ones read below. Only the
      // keys that differ are listed; the rest are spelled alike.
      static const std::pair<const char*, const char*> kKeys[] = {
          {"num_refiner_layers", "token_refiner_num_layers"},
          {"ffn_dim", "ffn_hidden_size"},
          {"in_channels", "latents_dim"},
          {"audio_in_channels", "audio_latents_dim"},
          {"freq_dim", "timestep_input_dim"},
          {"time_embed_hidden_dim", "time_embed_hidden_size"},
          {"rope_freq_dim", "rope_inv_freq_len"},
      };
      std::string j = "{";
      for (const auto& [k, v] : co) {
        std::string key(k);
        for (const auto& [from, to] : kKeys) {
          if (key == from) { key = to; }
        }
        if (j.size() > 1) { j += ", "; }
        j += "\"" + key + "\": " + v.to_json();
      }
      j += "}";
      cfg = FlexData::from_json(j);
      diffusers = true;
    } else if (cls != "MiniMaxH3DiTModel") {
      return fail("not a MiniMaxH3DiTModel config (_class_name=" + cls + ")");
    }
  }
  auto o = cfg.as_object();
  // The bytes' qkv grouping follows the SOURCE, not the tensors -- both
  // layouts spell the projection identically. See Config::qkv_per_head.
  // An EXPLICIT `qkv_per_head` wins over the source, because a
  // checkpoint DERIVED from a Comfy-Org one (model-quantize's output)
  // is an ordinary directory that has copied the flat order through:
  // there is nothing left in its shape or its path to infer it from,
  // so the producer has to state it and this has to believe it.
  out.qkv_per_head = diffusers ? false
                     : o.contains("qkv_per_head")
                         ? o.at("qkv_per_head").as_bool(true)
                         : !is_comfy;
  auto gi = [&](const char* k, int d) {
    return o.contains(k) ? (int)o.at(k).as_int(d) : d;
  };
  auto gf = [&](const char* k, float d) {
    return o.contains(k) ? (float)o.at(k).as_real(d) : d;
  };
  out.hidden         = gi("hidden_size", 5376);
  out.n_heads        = gi("num_attention_heads", 56);
  out.head_dim       = gi("attention_head_dim", 128);
  out.n_layers       = gi("num_layers", 50);
  out.n_refiner      = gi("token_refiner_num_layers", 2);
  out.ffn            = gi("ffn_hidden_size", 14336);
  out.video_channels = gi("latents_dim", 24);
  out.audio_channels = gi("audio_latents_dim", 32);
  out.audio = !o.contains("audio_enabled") ||
              o.at("audio_enabled").as_bool(true);
  out.text_dim       = gi("text_dim", 5120);
  out.freq_dim       = gi("timestep_input_dim", 256);
  out.time_hidden    = gi("time_embed_hidden_size", 5376);
  out.time_dim       = gi("time_embed_dim", 2688);
  out.curve_grid     = std::max(0, gi("adaln_curve_grid", 0));
  out.flash          = flash;
  out.dropped_blocks = dropped;
  out.rope_freq_dim  = gi("rope_inv_freq_len", 16);
  out.rope_theta     = gf("rope_theta", 10000.0f);
  out.norm_eps       = gf("norm_eps", 1e-5f);
  out.qk_norm_eps    = gf("qk_norm_eps", 1e-5f);
  out.final_norm_eps = gf("final_norm_eps", 1e-5f);
  if (o.contains("patch_size")) {
    FlexData ps = o.at("patch_size");
    auto arr = ps.as_array();
    if (arr.size() == 3) {
      out.patch_t = (int)arr[0].as_int(1);
      out.patch_h = (int)arr[1].as_int(2);
      out.patch_w = (int)arr[2].as_int(2);
    }
  }
  // The AdaLN width is the load-bearing consistency check: it has to be
  // exactly 6 modulation vectors x 3 modalities. If the checkpoint ever
  // grows a fourth modality, every row index in the packed layout shifts
  // and the model would still run -- reading the wrong table row for
  // every audio token.
  const int adaln = gi("adaln_out_features", out.adaln_out());
  if (adaln != out.adaln_out()) {
    return fail(fmt("adaln_out_features {} is not 6 * hidden {} * {} "
                    "modalities = {}", adaln, out.hidden,
                    h3::kModalityNum, out.adaln_out())());
  }
  const int fadaln = gi("final_adaln_out_features", 2 * out.hidden);
  if (fadaln != 2 * out.hidden) {
    return fail(fmt("final_adaln_out_features {} is not 2 * hidden {}",
                    fadaln, out.hidden)());
  }
  if (out.patch_t != 1) {
    return fail("only patch_size[0] == 1 (no temporal patching) is supported");
  }
  // The pruned AdaLN reads points of the table's width: ComfyUI's 8,
  // EverWorld-Omni's 12 (h3_adaln_pruned_f16 takes any up to
  // kMaxCurveDim).
  if (out.pruned() && (out.time_dim < 1 || out.time_dim > kMaxCurveDim ||
                       out.curve_grid < 2)) {
    return fail(fmt("a pruned AdaLN of {} x {} (adaln_t_table) is not a "
                    "curve this model reads (1 to {} wide)", out.curve_grid,
                    out.time_dim, kMaxCurveDim)());
  }
  if (out.head_dim != 128) {
    return fail("only attention_head_dim 128 is supported (the steel "
                "flash-attention kernel this model runs on is bd128)");
  }
  if (out.rope_rot() > out.head_dim) {
    return fail("6 * rope_inv_freq_len exceeds attention_head_dim");
  }
  return true;
}

// ---- weight loading --------------------------------------------------

// Copied or Mapped for the bytes this model KEEPS, decided by the
// residency verdict rather than per call.
//
//   PRELOADING -> Mapped. Everything is resident either way, so owning
//     the bytes buys nothing and costs their KIND: clean file pages the
//     kernel drops for free become anonymous memory it can only
//     compress. load_mapped() wrapping the whole shard is the usual
//     objection to mapping and does not apply here -- the whole
//     checkpoint being resident is what preloading MEANS.
//   STREAMING  -> Copied, for the pinned prefix as well as the tail. A
//     prefix the kernel can evict is not a prefix, and a forward is a
//     cyclic scan: the one access pattern an LRU page cache handles
//     worst, dropping each block exactly before it comes round again.
//
//   PRELOADING WITH THE WIRED POOL ON -> Copied, which reverses the
//     first case and is the point of the pool. Mapped weights can be
//     neither wired, parked nor pooled: mlock refuses read-only file
//     mappings (MEASURED on the M4 Pro: ENOMEM after ~4 GB against a
//     49 GB pool and a 53.7 GB vm.user_wire_limit, while the same call
//     wires 12-15 GB of anonymous buffers), and for_each_weight()
//     enumerates cached COPIED entries only. So a mapped preload is
//     invisible to every mechanism in docs/MODEL-MEMORY.md except the
//     accounting -- 33 GB the model holds, the pool cannot protect and
//     a peer cannot reclaim.
//
// MEASURED on the sibling LTX-2.5 DiT at 960x544x121, preloaded on a
// 64 GB box: 409.7 s of denoise mapped against 473.5 s owning the same
// bytes, the copied arm at 36 GB compressed with its own weights 2-3%
// resident.
//
// READ THAT NUMBER WITH ITS OWN SECOND CLAUSE. The copied arm lost
// because it was BEING COMPRESSED -- 36 GB of it, 2-3% resident -- which
// is the exact failure wiring exists to prevent, and it was measured
// with no pool to wire into. It says owning bytes the compressor can
// take is worse than mapping them. It does not say owning bytes the
// compressor CANNOT take is worse, and that is the arm this enables.
//
// RE-MEASURED with the pool on, H3 at 960x544x21 / 4 steps on the M4
// Pro, arms INTERLEAVED (copied, mapped, copied, mapped) so a thermal
// drift cannot be read as a result: 186 / 174 s wired against 198 /
// 238 s mapped -- 1.21x, and the mapped arm's 40 s spread against the
// wired arm's 12 s is the page cache being unpredictable in exactly the
// way wiring removes. The box got HEALTHIER, not tighter: compression
// fell from 2060 to 991 MB across the run and swap fell with it, while
// 35 GB sat wired.
//
// A shard the file cannot map falls back to a copy regardless, so this
// is never worse than Copied -- but the log, not this rule, is what says
// whether a preload actually mapped.
static WeightSet::Residency
kept_residency_(bool stream_blocks, bool wire_resident)
{
  return (stream_blocks || wire_resident) ? WeightSet::Residency::Copied
                                          : WeightSet::Residency::Mapped;
}

// The budget bake_adaln checks its tables against. One definition, so
// the prediction below and the refusal there cannot drift apart.
static std::size_t
adaln_table_budget_()
{
  const char* e = std::getenv("VPIPE_H3_ADALN_BAKE_MAX_MB");
  const long v = (e != nullptr) ? std::atol(e) : 0;
  return (std::size_t)(v > 0 ? v : 1536) << 20;
}

namespace {

// fp8_widen_bytes off a surveyed checkpoint: the widest of its FP8 /
// int8 / W4A8 / NVFP4 weights as bf16 (a nibble weight's K is twice its
// stored width), and the fused q|k|v when a block's projections are among them
// -- a file that stores q, k and v apart is widened fused, as it loads.
std::size_t
widen_of_(const MetalLlamaWeights& w, const fp8::Layout& lay,
          const MetalMiniMaxH3Transformer::Config& c)
{
  std::size_t n = 0;
  bool block = false;
  for (const auto& [nm, fw] : lay.weights) {
    const auto* ti = w.info(nm);
    if (ti == nullptr || ti->shape.size() != 2) { continue; }
    const std::size_t k = (std::size_t)fp8::logical_cols(fw, ti->shape[1]);
    n = std::max(n, (std::size_t)ti->shape[0] * k);
    block = block || nm.compare(0, 7, "blocks.") == 0;
  }
  if (block) {
    n = std::max(n, (std::size_t)3 * (std::size_t)c.inner() *
                        (std::size_t)c.hidden);
  }
  return n * 2;
}

}  // namespace

std::size_t
MetalMiniMaxH3Transformer::fp8_widen_bytes(const std::string& dit_dir,
                                           const Config& c)
{
  auto w = MetalLlamaWeights::open_model(
      resolve_dit_dir(dit_dir, c.partition));
  if (!w.has_value()) { return 0; }
  fp8::Layout lay;
  std::string err;
  if (!fp8::scan(*w, &lay, &err, /*int8=*/true, /*nvfp4=*/true) ||
      !lay.any()) {
    return 0;
  }
  return widen_of_(*w, lay, c);
}

std::size_t
MetalMiniMaxH3Transformer::streaming_floor_bytes(const std::string& dit_dir)
{
  auto wts = MetalLlamaWeights::open_model(dit_dir);
  if (!wts.has_value()) { return 0; }
  // AdaLN excluded: the bake retires it before the first forward, so a
  // slot never carries it for long and counting it would make the floor
  // 1.6x what the model settles at.
  // HYPERFLOW H3 FLASH: its low-rank pairs are held resident from load
  // (load_lowrank_), not streamed -- every pair in the floor, and the
  // slots sized by the widest block WITHOUT its pairs. The banded q|k|v
  // is held padded to its widest part, as load_lowrank_ lays it out.
  auto is_pair = [](const std::string& nm) {
    auto ends = [&](const char* x) {
      const std::size_t n = std::strlen(x);
      return nm.size() > n && nm.compare(nm.size() - n, n, x) == 0;
    };
    return nm.rfind("blocks.", 0) == 0 &&
           (ends(".down.weight") || ends(".up.weight"));
  };
  bool flash = false;
  for (const std::string& nm : wts->tensor_names()) {
    if (is_pair(nm)) { flash = true; break; }
  }
  if (flash) {
    std::size_t trunk = 0, pairs = 0;
    std::map<int, std::size_t> block;
    // Per block: q / k / v's widest rank, and their K (hidden) and N.
    struct Qkv { std::int64_t pr = 0, k = 0, n = 0; };
    std::map<int, Qkv> qkv;
    for (const std::string& nm : wts->tensor_names()) {
      if (stream_sizing_alias(nm)) { continue; }
      const auto* ti = wts->info(nm);
      const std::size_t nb = ti != nullptr ? (std::size_t)ti->nbytes : 0;
      if (nm.rfind("blocks.", 0) != 0) { trunk += nb; continue; }
      const std::size_t dot = nm.find('.', 7);
      if (dot == std::string::npos) { trunk += nb; continue; }
      const int L = std::atoi(nm.substr(7, dot - 7).c_str());
      if (is_pair(nm)) {
        const bool part = nm.find(".attn.q_proj.") != std::string::npos ||
                          nm.find(".attn.k_proj.") != std::string::npos ||
                          nm.find(".attn.v_proj.") != std::string::npos;
        if (!part || ti == nullptr || ti->shape.size() != 2) {
          pairs += nb;
          continue;
        }
        Qkv& q = qkv[L];
        if (nm.find(".down.") != std::string::npos) {
          q.pr = std::max<std::int64_t>(q.pr, ti->shape[0]);
          q.k = ti->shape[1];
        } else {
          q.n = ti->shape[0];
        }
        continue;
      }
      if (nm.find("adaln") != std::string::npos) { continue; }
      block[L] += nb;
    }
    for (const auto& [L, q] : qkv) {
      (void)L;
      pairs += (std::size_t)(3 * q.pr * q.k + 3 * q.n * q.pr) * 2;
    }
    std::size_t widest = 0;
    for (const auto& [L, b] : block) {
      (void)L;
      widest = std::max(widest, b);
    }
    std::size_t pruned = 0;
    if (wts->has("adaln_t_table")) {
      for (const std::string& nm : wts->tensor_names()) {
        if (nm.rfind("blocks.", 0) == 0 &&
            nm.find("adaln_proj") != std::string::npos) {
          if (const auto* ti = wts->info(nm)) {
            pruned += (std::size_t)ti->nbytes;
          }
        }
      }
    }
    return trunk + pairs + 2 * widest + pruned;
  }
  const std::size_t f = stream_floor_bytes(*wts, "blocks.", "adaln");
  // PRUNED, nothing is baked: the projections (77 MB at bf16) are held
  // in the trunk as stored, from load, so the floor carries them.
  if (f == 0 || !wts->has("adaln_t_table")) { return f; }
  std::size_t pruned = 0;
  for (const std::string& nm : wts->tensor_names()) {
    if (nm.rfind("blocks.", 0) != 0 ||
        nm.find("adaln_proj") == std::string::npos) {
      continue;
    }
    if (const auto* ti = wts->info(nm)) { pruned += (std::size_t)ti->nbytes; }
  }
  return f + pruned;
}

std::size_t
MetalMiniMaxH3Transformer::adaln_retired_bytes(const std::string& dit_dir)
{
  auto wts = MetalLlamaWeights::open_model(dit_dir);
  if (!wts.has_value()) { return 0; }
  // Pruned, there is no bake (bake_adaln refuses it) and nothing retires.
  if (wts->has("adaln_t_table")) { return 0; }
  std::size_t n = 0;
  for (const std::string& nm : wts->tensor_names()) {
    if (nm.find("adaln_proj") == std::string::npos) { continue; }
    const auto* ti = wts->info(nm);
    if (ti != nullptr) { n += (std::size_t)ti->nbytes; }
  }
  return n;
}

bool
MetalMiniMaxH3Transformer::adaln_bake_certain(const Config& cfg, int max_rows)
{
  if (max_rows <= 0 || cfg.pruned()) { return false; }
  if (std::getenv("VPIPE_H3_NO_ADALN_BAKE") != nullptr) { return false; }
  // The same arithmetic bake_adaln refuses on, with the caller's WORST
  // case for the row count. Certain only when even that fits.
  return adaln_table_bytes_for(cfg, max_rows) <= adaln_table_budget_();
}

std::size_t
MetalMiniMaxH3Transformer::adaln_table_bytes_for(const Config& cfg,
                                                 int max_rows)
{
  if (max_rows <= 0) { return 0; }
  const std::size_t T = (std::size_t)max_rows;
  const std::size_t D = (std::size_t)cfg.adaln_out();
  const std::size_t FD = (std::size_t)(2 * cfg.hidden);
  return T * D * 2 * (std::size_t)cfg.n_layers + T * FD * 2;
}

SharedBuffer
MetalMiniMaxH3Transformer::weight_(WeightSet& ws, const std::string& nm,
                                   Retain r)
{
  const auto* info = ws.src().info(nm);
  if (info == nullptr) { return {}; }
  if (info->dtype == "BF16") {
    // Already the forward's dtype, so the model keeps it AS IS; whose
    // memory it is follows kept_residency_ above.
    const auto res = kept_residency_(_stream_blocks, _wire.on());
    return r == Retain::Streamed
               ? ws.stream_tensor(nm, _mc, res)
               : ws.tensor(nm, _mc, res);
  }
  // F32 in the checkpoint: a genuine transform the model then keeps, and
  // the source bytes are dropped -- which is exactly a derived entry.
  auto build = [&]() -> SharedBuffer { return to_bf16_(ws.src(), _mc, nm); };
  if (r == Retain::Streamed) { return ws.stream_derived(build); }
  return ws.derived(std::string(kKey) + nm, build);
}

bool
MetalMiniMaxH3Transformer::set_step_heads(std::shared_ptr<WeightSet> ws,
                                          std::string* err)
{
  auto fail = [&](std::string m) {
    if (err != nullptr) { *err = std::move(m); }
    return false;
  };
  if (!ws) { return fail("no weight set for the per-step heads"); }
  const int VPE = _cfg.video_patch_elems(), H = _cfg.hidden;
  const auto* wi = ws->src().info("video_out.weight");
  const auto* bi = ws->src().info("video_out.bias");
  if (wi == nullptr || bi == nullptr) {
    return fail("the per-step heads' file has no video_out.weight / "
                "video_out.bias");
  }
  if (wi->shape.size() != 3 || wi->shape[1] != VPE || wi->shape[2] != H ||
      bi->shape.size() != 2 || bi->shape[0] != wi->shape[0] ||
      bi->shape[1] != VPE || wi->shape[0] <= 0) {
    return fail(fmt("the per-step heads are not [steps, {}, {}] and "
                    "[steps, {}]", VPE, H, VPE)());
  }
  const int S = (int)wi->shape[0];
  // Read once; each head's builder slices its own (a derived entry is
  // built inside its builder, which here only copies).
  std::vector<float> wf, bf;
  if (!to_host_f32_(*ws, _mc, "video_out.weight", wf) ||
      !to_host_f32_(*ws, _mc, "video_out.bias", bf)) {
    return fail("the per-step heads cannot be read");
  }
  auto slice = [&](const std::vector<float>& src, std::size_t off,
                   std::size_t n) -> SharedBuffer {
    SharedBuffer b = _mc->make_shared_buffer(n * 2);
    if (b.empty()) { return b; }
    auto* d = static_cast<std::uint16_t*>(b.contents());
    for (std::size_t i = 0; i < n; ++i) { d[i] = f32_to_bf16_(src[off + i]); }
    return b;
  };
  std::vector<Linear> heads((std::size_t)S);
  const std::size_t wn = (std::size_t)VPE * H;
  for (int s = 0; s < S; ++s) {
    Linear& l = heads[(std::size_t)s];
    l.w = ws->derived(std::string(kKey) + "pdd/" + std::to_string(s) + "/w",
                      [&]() { return slice(wf, (std::size_t)s * wn, wn); });
    l.b = ws->derived(std::string(kKey) + "pdd/" + std::to_string(s) + "/b",
                      [&]() {
                        return slice(bf, (std::size_t)s * VPE,
                                     (std::size_t)VPE);
                      });
    if (l.w.empty() || l.b.empty()) {
      return fail("the per-step heads cannot be allocated");
    }
  }
  _step_out = std::move(heads);
  _step_ws  = std::move(ws);
  return true;
}

std::size_t
MetalMiniMaxH3Transformer::step_heads_bytes() const
{
  std::size_t n = 0;
  for (const Linear& l : _step_out) { n += l.w.byte_size() + l.b.byte_size(); }
  return n;
}

SharedBuffer
MetalMiniMaxH3Transformer::text_shift_buffer(const std::vector<float>& v) const
{
  if ((int)v.size() != _cfg.hidden) { return {}; }
  SharedBuffer b = _mc->make_shared_buffer(v.size() * 2);
  if (b.empty()) { return b; }
  auto* d = static_cast<std::uint16_t*>(b.contents());
  for (std::size_t i = 0; i < v.size(); ++i) { d[i] = f32_to_bf16_(v[i]); }
  return b;
}

bool
MetalMiniMaxH3Transformer::set_dials(const std::vector<float>& pre,
                                     const std::vector<float>& post,
                                     std::string* err)
{
  auto fail = [&](std::string m) {
    if (err != nullptr) { *err = std::move(m); }
    return false;
  };
  const std::size_t H = (std::size_t)_cfg.hidden;
  if ((!pre.empty() && pre.size() != H) ||
      (!post.empty() && post.size() != H)) {
    return fail(fmt("a dial must be {} wide (this DiT's hidden size)", H)());
  }
  // New buffers, never these rewritten: a forward encoded with the old
  // ones keeps them by reference.
  SharedBuffer bias, shift;
  if (!pre.empty()) {
    // The bias as ComfyUI patches it, `weight += strength * diff` in f32
    // and the sum rounded once to the bias's bf16.
    bias = _mc->make_shared_buffer(H * 2);
    if (bias.empty()) { return fail("no memory for a dial's bias"); }
    const auto* b = _cond_proj.b.empty()
                        ? nullptr
                        : static_cast<const std::uint16_t*>(
                              _cond_proj.b.contents());
    auto* d = static_cast<std::uint16_t*>(bias.contents());
    for (std::size_t i = 0; i < H; ++i) {
      d[i] = f32_to_bf16_((b != nullptr ? bf16_to_f32_(b[i]) : 0.0f) + pre[i]);
    }
  }
  if (!post.empty()) {
    shift = text_shift_buffer(post);
    if (shift.empty()) { return fail("no memory for a dial's shift"); }
  }
  _dial_bias = std::move(bias);
  _dial_post = std::move(shift);
  return true;
}

MetalMiniMaxH3Transformer::Linear
MetalMiniMaxH3Transformer::linear_(WeightSet& ws, const std::string& nm,
                                   bool bias, Retain r)
{
  // Stored in pieces (the diffusers layout): assembled whole.
  if (const auto parts = minimax_h3::assembled_parts(ws.src(), nm);
      !parts.empty()) {
    return assemble_(ws, nm, parts, bias, r);
  }
  Linear l;
  if (bias) { l.b = weight_(ws, nm + ".bias", r); }
  const MetalLlamaWeights& src = ws.src();
  const auto* si = src.info(nm + ".scales");
  const auto* ci = src.info(nm + ".weight");
  if (_quant_bits > 0 && si != nullptr && ci != nullptr &&
      si->shape.size() == 2 && ci->shape.size() == 2) {
    // Per-WEIGHT bit width rather than the config's, so a mixed 4/8
    // checkpoint loads as-is: codes cols = K*bits/32 and scales cols =
    // K/group, so bits = codes_cols*32 / (scales_cols*group).
    const long gcols = ci->shape[1];
    const long scols = si->shape[1];
    const long K = scols * (long)_quant_group;
    const int bits = K > 0 ? (int)(gcols * 32 / K) : 0;
    l.bits = (bits == 8) ? 8 : 4;
    // The packed codes are the dominant bytes of a quantized pack, so
    // they take the same residency rule as everything else the model
    // KEEPS -- see kept_residency_(). Read separately from weight_()
    // only because they are raw u32 rather than the compute dtype.
    l.codes  = r == Retain::Streamed
                   ? ws.stream_tensor(nm + ".weight", _mc,
                                      kept_residency_(_stream_blocks,
                                                      _wire.on()))
                   : ws.tensor(nm + ".weight", _mc,
                               kept_residency_(_stream_blocks,
                                               _wire.on()));
    l.scales = weight_(ws, nm + ".scales", r);
    l.qbias  = weight_(ws, nm + ".biases", r);
    if (!l.codes.empty() && !l.scales.empty() && !l.qbias.empty()) {
      l.quantized = true;
      return l;
    }
    l.codes = {}; l.scales = {}; l.qbias = {};
  }
  // FP8: the file's codes, kept at their own size and widened per GEMM
  // (fp8_dense_) -- the same residency rule as every other byte the
  // model keeps. An FP8 weight whose codes or scale cannot be read comes
  // back EMPTY, never as a dense read of the codes.
  if (const fp8::Weight* fw = _f8.find(nm + ".weight"); fw != nullptr) {
    if (ci == nullptr || ci->shape.size() != 2) { return l; }
    const auto res = kept_residency_(_stream_blocks, _wire.on());
    l.codes = r == Retain::Streamed
                  ? ws.stream_tensor(nm + ".weight", _mc, res)
                  : ws.tensor(nm + ".weight", _mc, res);
    bool sok = true;
    l.f8_scale = fp8::scale_buffer(src, *fw, (std::size_t)ci->shape[0],
                                   _mc, &sok);
    if (l.codes.empty() || !sok) { return Linear{}; }
    l.f8         = fw->format;
    l.f8_per_row = fw->per_row;
    l.f8_rot     = fw->rot_group;
    // W4A8 and NVFP4: their group scales beside the codes (held as they
    // are, the same way); W4A8's codebook, 16 f32; NVFP4's spelling and
    // its AWQ scale, f32 a column (read once: it is a column's, never
    // refilled).
    if (fw->format == fp8::Format::kW4A8 ||
        fw->format == fp8::Format::kNVFP4) {
      l.f8_qgroup = fw->qgroup;
      l.f8_srel = r == Retain::Streamed
                      ? ws.stream_tensor(fw->s_rel, _mc, res)
                      : ws.tensor(fw->s_rel, _mc, res);
      if (l.f8_srel.empty()) { return Linear{}; }
      if (fw->format == fp8::Format::kNVFP4) {
        l.f8_nhi = fw->nibble_hi;
        l.f8_swz = fw->swizzled;
        bool pok = true;
        l.f8_pq = fp8::pre_quant_buffer(src, *fw, _mc, &pok);
        if (!pok) { return Linear{}; }
      }
      if (!fw->codebook.empty()) {
        l.f8_cb = _mc->make_shared_buffer(16 * sizeof(float));
        if (l.f8_cb.empty() ||
            !src.read_into(fw->codebook, l.f8_cb.contents(),
                           16 * sizeof(float))) {
          return Linear{};
        }
      }
    }
    return l;
  }
  l.w = weight_(ws, nm + ".weight", r);
  return l;
}

namespace {

// `rows` -- [first, end) each -- of an [N, rb]-byte buffer, each row's
// bytes [c0, c1) (c1 0: to its end), copied in order into a buffer of
// their own: a rank's share of a weight (Config::tp). Empty when the
// buffer is not N rows or a range falls outside it.
SharedBuffer
tp_cut_(MetalCompute* mc, const SharedBuffer& src, int N,
        const std::vector<std::pair<int, int>>& rows, std::size_t c0,
        std::size_t c1)
{
  if (src.empty() || N <= 0 || src.byte_size() % (std::size_t)N != 0) {
    return {};
  }
  const std::size_t rb = src.byte_size() / (std::size_t)N;
  if (c1 == 0) { c1 = rb; }
  if (c0 >= c1 || c1 > rb) { return {}; }
  std::size_t n = 0;
  for (const auto& [a, b] : rows) {
    if (a < 0 || b > N || a >= b) { return {}; }
    n += (std::size_t)(b - a);
  }
  SharedBuffer out = mc->make_shared_buffer(n * (c1 - c0));
  if (out.empty()) { return {}; }
  const auto* sp = static_cast<const std::uint8_t*>(src.contents());
  auto* dp = static_cast<std::uint8_t*>(out.contents());
  for (const auto& [a, b] : rows) {
    if (c0 == 0 && c1 == rb) {
      std::memcpy(dp, sp + (std::size_t)a * rb, (std::size_t)(b - a) * rb);
      dp += (std::size_t)(b - a) * rb;
      continue;
    }
    for (int r = a; r < b; ++r) {
      std::memcpy(dp, sp + (std::size_t)r * rb + c0, c1 - c0);
      dp += c1 - c0;
    }
  }
  return out;
}

}

namespace {

// The int8 context a model of `cfg` runs (Config::i8_gemm, its tier), or
// null where none is: load() and the plan's tp_held_bytes ask the same.
std::unique_ptr<I8GemmContext>
h3_i8_context_(MetalCompute* mc, const MetalMiniMaxH3Transformer::Config& c)
{
  auto i8 = std::make_unique<I8GemmContext>(mc, c.i8_gemm, /*bf16=*/true);
  i8->set_tier(c.i8_tier >= 2   ? I8GemmContext::Tier::kToken
               : c.i8_tier == 1 ? I8GemmContext::Tier::kFast
                                : I8GemmContext::Tier::kAccurate);
  i8->set_token_rotation(c.i8_tier == 2);
  i8->set_autotune(c.autotune);
  if (!i8->enabled()) { return nullptr; }
  return i8;
}

// Whether the main blocks hold the int8 tier's layout under `i8`.
bool
h3_i8_layout_(const I8GemmContext* i8,
              const MetalMiniMaxH3Transformer::Config& c)
{
  return i8 != nullptr && i8->tier() != I8GemmContext::Tier::kAccurate &&
         !c.ane_ffn && i8->fast_group(c.hidden) > 0;
}

// The group a dense [N, K] share takes in its tier's layout (tp_fast_),
// or 0 where it stays as cut: no group divides K, or too few rows.
int
h3_share_group_(const I8GemmContext& i8, int N, int K)
{
  const int gc = i8.fast_group(K);
  if (gc <= 0 || N < 16 ||
      (gc == I8GemmContext::kTokenGroup && (N % 4) != 0)) {
    return 0;
  }
  return gc;
}

// What tp_fast_ makes of a dense [N, K] share under `i8` (its layout's
// codes and scales), or 0 where it leaves the share as cut.
std::size_t
h3_fast_share_bytes_(const I8GemmContext& i8, int N, int K)
{
  const int gc = h3_share_group_(i8, N, K);
  if (gc <= 0) { return 0; }
  return (std::size_t)N * (std::size_t)K +
         I8GemmContext::fast_scale_bytes(N, K, gc);
}

}  // namespace

// A rank's share of a block projection, CUT from the checkpoint's whole
// one: the fused q|k|v and fc1 by their output ROWS -- the rank's heads,
// each head's q, k and v rows in either qkv layout, and its feed-forward
// rows, gate and up alike -- the out projection and fc2 by their input
// COLUMNS over the same heads and rows, so each of the two yields a
// partial sum. The whole weight is read UNCACHED (Retain::Streamed, so
// the weight set keeps none of it) and the share copied out of it. Dense
// bf16, the MLX affine packs, and one-byte codes -- FP8, ComfyUI's int8
// ConvRot -- held as stored; anything else (W4A8, NVFP4, Draw Things'
// i8x) is refused by name.
MetalMiniMaxH3Transformer::Linear
MetalMiniMaxH3Transformer::tp_linear_(WeightSet& ws, const std::string& nm,
                                      TpCut cut, bool fast, std::string* err)
{
  auto fail = [&](const std::string& why) {
    if (err != nullptr) { *err = nm + ": " + why; }
    return Linear{};
  };
  // A dense bf16 weight cut by its ROWS -- q|k|v, fc1: 70% of a block's
  // bytes -- has only the share's rows READ, straight into the share
  // (MetalLlamaWeights::pread_range_into: a range a row band); a column
  // cut needs every row, and is read whole and cut, as anything else (an
  // affine pack, an assembled or FP8 weight) is. NOT through the file's
  // mapping: on a box whose cache does not hold the checkpoint the pages
  // then fault in a few at a time -- MEASURED on the M5 Max (64 GB) at
  // three times this read.
  const TpPart part = tp_part_(cut);
  {
    const MetalLlamaWeights& src = ws.src();
    const auto* wi = src.info(nm + ".weight");
    if (part.k1 == 0 && wi != nullptr && wi->dtype == "BF16" &&
        wi->shape.size() == 2 && wi->shape[0] == part.N &&
        src.info(nm + ".scales") == nullptr &&
        _f8.find(nm + ".weight") == nullptr &&
        minimax_h3::assembled_parts(src, nm).empty() &&
        std::getenv("VPIPE_H3_TP_WHOLE_READ") == nullptr) {
      const std::size_t rb = (std::size_t)wi->shape[1] * 2;
      std::size_t n = 0;
      for (const auto& [a, b] : part.rows) { n += (std::size_t)(b - a); }
      Linear l;
      l.w = _mc->make_shared_buffer(n * rb);
      bool ok = !l.w.empty();
      auto* d = static_cast<std::uint8_t*>(ok ? l.w.contents() : nullptr);
      for (const auto& [a, b] : part.rows) {
        if (!ok) { break; }
        ok = src.pread_range_into(nm + ".weight", (std::uint64_t)a * rb,
                                  (std::size_t)(b - a) * rb, d);
        d += (std::size_t)(b - a) * rb;
      }
      if (ok) {
        l.n = (int)n;
        l.k = (int)wi->shape[1];
        std::string ferr;
        if (fast && !tp_fast_(l, &ferr)) { return fail(ferr); }
        return l;
      }
    }
  }
  // ComfyUI's int8 ConvRot on the token tier is read as stored
  // (i8_linear_), not widened -- asked only of a ConvRot weight on a main
  // block (the refiner keeps its own, as the unsplit model's does): for
  // anything else i8_linear_ CONVERTS -- a whole read and a quantization
  // on a queue of its own -- which a share would throw away and read
  // again, every streamed block of every forward. Anything else as
  // linear_ reads it.
  Linear w;
  if (const fp8::Weight* fw = _f8.find(nm + ".weight");
      fast && fw != nullptr && fw->rot_group > 0) {
    w = i8_linear_(ws, nm, Retain::Streamed);
    if (w.cr == 0) { w = Linear{}; }
  }
  if (w.empty()) { w = linear_(ws, nm, false, Retain::Streamed); }
  if (w.empty()) { return fail("not in the checkpoint"); }
  // ComfyUI's int8 CONVROT on the token tier, as stored (i8_linear_): int8
  // codes a row over all of K, in ConvRot's basis -- a rotation within
  // groups of `cr` columns -- and one scale a row. A row cut keeps whole
  // rows and their scales; a column cut on the rotation's group edges
  // keeps whole groups, each row's scale its own: the share's product is
  // the share of the whole one's, its activation rotated in the same
  // groups. (A W4A8 weight's nibbles, and a cut off a group's edge, are
  // refused below.)
  if (w.cr > 0 && !w.cr_w4 && w.gc == I8GemmContext::kTokenGroup &&
      !w.codes.empty() && !w.cscales.empty()) {
    const int N = part.N;
    const int k0 = part.k0, k1 = part.k1;
    if (k1 > 0 && (k0 % w.cr != 0 || k1 % w.cr != 0)) {
      return fail(fmt("its share's columns [{}, {}) are not whole ConvRot "
                      "groups of {}: split the heads and feed-forward rows "
                      "so every share's columns start on a multiple of {}",
                      k0, k1, w.cr, w.cr)());
    }
    Linear l;
    l.gc = w.gc;
    l.cr = w.cr;
    l.codes = tp_cut_(_mc, w.codes, N, part.rows, (std::size_t)k0,
                      (std::size_t)k1);
    l.cscales = tp_cut_(_mc, w.cscales, N, part.rows, 0, 0);
    if (l.codes.empty() || l.cscales.empty()) {
      return fail("its share could not be cut");
    }
    for (const auto& [a, b] : part.rows) { l.n += b - a; }
    l.k = k1 > 0 ? k1 - k0 : w.k;
    return l;
  }
  // ONE-BYTE CODES HELD AS STORED, widened per GEMM (fp8_dense_): an
  // FP8 weight, and ComfyUI's int8 ConvRot where the blocks hold no int8
  // layout -- under the Neural Engine's tier (h3_i8_layout_), at
  // Accurate. Cut as a dense weight's bytes, each row's scale with its
  // row (one for all kept whole); a column cut on the rotation's group
  // edges, so the widening undoes it a group at a time from the share's
  // first column as from the whole's. (W4A8 and NVFP4 nibbles refused
  // below.)
  if (w.is_fp8() &&
      (w.f8 == fp8::Format::kE4M3 || w.f8 == fp8::Format::kE5M2 ||
       w.f8 == fp8::Format::kI8) &&
      w.gc == 0 && !w.i8x) {
    const int N = part.N;
    const int k0 = part.k0, k1 = part.k1;
    if (k1 > 0 && w.f8_rot > 0 && (k0 % w.f8_rot != 0 ||
                                   k1 % w.f8_rot != 0)) {
      return fail(fmt("its share's columns [{}, {}) are not whole ConvRot "
                      "groups of {}: split the heads and feed-forward rows "
                      "so every share's columns start on a multiple of {}",
                      k0, k1, w.f8_rot, w.f8_rot)());
    }
    Linear l;
    l.f8 = w.f8;
    l.f8_rot = w.f8_rot;
    l.f8_per_row = w.f8_per_row;
    l.codes = tp_cut_(_mc, w.codes, N, part.rows, (std::size_t)k0,
                      (std::size_t)k1);
    if (!w.f8_scale.empty()) {
      if (w.f8_per_row) {
        l.f8_scale = tp_cut_(_mc, w.f8_scale, N, part.rows, 0, 0);
      } else {
        l.f8_scale = _mc->make_shared_buffer(w.f8_scale.byte_size());
        if (!l.f8_scale.empty()) {
          std::memcpy(l.f8_scale.contents(), w.f8_scale.contents(),
                      w.f8_scale.byte_size());
        }
      }
      if (l.f8_scale.empty()) { return fail("its share could not be cut"); }
    }
    if (l.codes.empty()) { return fail("its share could not be cut"); }
    return l;
  }
  if (w.is_fp8() || w.gc > 0 || w.i8x) {
    return fail("a split DiT reads dense or affine weights, one-byte FP8 "
                "or int8 codes, or int8 ConvRot codes on the int8 Per "
                "Token tier, only");
  }
  const int N = part.N;
  const std::vector<std::pair<int, int>>& rows = part.rows;
  const int k0 = part.k0, k1 = part.k1;   // a column cut, in K
  Linear l;
  if (w.quantized) {
    const int g = _quant_group;
    if (k1 > 0 && (k0 % g != 0 || k1 % g != 0)) {
      return fail(fmt("its share's columns [{}, {}) are not whole groups "
                      "of {}", k0, k1, g)());
    }
    l.quantized = true;
    l.bits = w.bits;
    // Codes: `32 / bits` columns a word; scales and biases: one a group.
    l.codes = tp_cut_(_mc, w.codes, N, rows, (std::size_t)k0 * w.bits / 8,
                      (std::size_t)k1 * w.bits / 8);
    l.scales = tp_cut_(_mc, w.scales, N, rows, (std::size_t)k0 / g * 2,
                       (std::size_t)k1 / g * 2);
    l.qbias = tp_cut_(_mc, w.qbias, N, rows, (std::size_t)k0 / g * 2,
                      (std::size_t)k1 / g * 2);
    if (l.codes.empty() || l.scales.empty() || l.qbias.empty()) {
      return fail("its share could not be cut");
    }
    for (const auto& [a, b] : rows) { l.n += b - a; }
    l.k = k1 > 0 ? k1 - k0 : (int)(w.codes.byte_size() * 8 /
                                   (std::size_t)N / (std::size_t)w.bits);
    std::string ferr;
    if (fast && !tp_fast_(l, &ferr)) { return fail(ferr); }
    return l;
  }
  l.w = tp_cut_(_mc, w.w, N, rows, (std::size_t)k0 * 2,
                (std::size_t)k1 * 2);
  if (l.w.empty()) { return fail("its share could not be cut"); }
  // Its int8 tier's layout, where one is asked for.
  int n = 0;
  for (const auto& [a, b] : rows) { n += b - a; }
  l.n = n;
  l.k = k1 > 0 ? k1 - k0 : (int)(w.w.byte_size() / 2 / (std::size_t)N);
  std::string ferr;
  if (fast && !tp_fast_(l, &ferr)) { return fail(ferr); }
  return l;
}

int
MetalMiniMaxH3Transformer::int8_layouts(bool refiner) const
{
  int n = 0;
  for (const Block& b : refiner ? _refiner : _blocks) {
    for (const Linear* l : {&b.qkv, &b.out, &b.fc1, &b.fc2}) {
      n += l->gc > 0 ? 1 : 0;
    }
  }
  return n;
}

MetalMiniMaxH3Transformer::TpPart
MetalMiniMaxH3Transformer::tp_part_(TpCut cut) const
{
  return tp_part_of_(_cfg, cut);
}

MetalMiniMaxH3Transformer::TpPart
MetalMiniMaxH3Transformer::tp_part_of_(const Config& c, TpCut cut)
{
  const TpShare& t = c.tp;
  const int HD = c.head_dim;
  const int I = t.n_heads * HD;               // the checkpoint's widths
  const int F = t.n_ffn;
  TpPart p;
  p.N = c.hidden;
  switch (cut) {
    case TpCut::kQkv:
      p.N = 3 * I;
      if (c.qkv_per_head) {
        p.rows = {{t.head0 * 3 * HD, t.head1 * 3 * HD}};
      } else {
        for (int part = 0; part < 3; ++part) {
          p.rows.push_back(
              {part * I + t.head0 * HD, part * I + t.head1 * HD});
        }
      }
      break;
    case TpCut::kFc1:
      p.N = 2 * F;
      p.rows = {{t.ffn0, t.ffn1}, {F + t.ffn0, F + t.ffn1}};
      break;
    case TpCut::kOut:
      p.rows = {{0, p.N}};
      p.k0 = t.head0 * HD;
      p.k1 = t.head1 * HD;
      break;
    case TpCut::kFc2:
      p.rows = {{0, p.N}};
      p.k0 = t.ffn0;
      p.k1 = t.ffn1;
      break;
  }
  return p;
}

// A rank's int8 tier: the share converted as i8_linear_ converts a kept
// block's dense projection -- the same group the share's own K takes
// (fast_group), the same quantizer -- and the bf16 copy let go. The
// rotation runs within the share's columns, so the out projection's and
// fc2's partial sums are each an orthogonal basis's, and their sum is
// the whole product's: no group crosses a rank's edge. (A width no
// group divides stays dense, on the accurate tier, as a checkpoint's
// would.) An affine pack's share converts as its whole one does
// (tp_fast_affine_): its cut scales and biases are the bf16 pair
// i8_linear_ hands the conversion, a group's columns never split.
bool
MetalMiniMaxH3Transformer::tp_fast_(Linear& l, std::string* err)
{
  if (!_i8_layout || _i8 == nullptr) { return true; }
  if (l.quantized) { return tp_fast_affine_(l, err); }
  if (l.w.empty()) { return true; }
  const int N = l.n, K = l.k;
  // (tp_held_bytes books the same rule: h3_fast_share_bytes_.)
  const int gc = h3_share_group_(*_i8, N, K);
  if (gc <= 0) { return true; }
  const std::size_t cb = (std::size_t)N * K;
  const std::size_t sb = I8GemmContext::fast_scale_bytes(N, K, gc);
  SharedBuffer codes = _mc->make_shared_buffer(cb);
  SharedBuffer scales = _mc->make_shared_buffer(sb);
  if (codes.empty() || scales.empty()) {
    if (err != nullptr) { *err = "no room for its int8 layout"; }
    return false;
  }
  // On the conversions' one stream: a new queue a projection cost ~1-2
  // ms of commit each, 200 times a load.
  if (!_cvt_stream.valid()) { _cvt_stream = _mc->make_command_stream(); }
  bool ok = false;
  {
    ComputeEncoder e = _cvt_stream.begin_compute();
    ok = _i8->encode_quant_fast(e, l.w, codes, scales, gc, N, K);
  }
  if (!ok || !_cvt_stream.commit().wait_ok(nullptr)) {
    if (err != nullptr) { *err = "its int8 layout could not be made"; }
    return false;
  }
  l.w = SharedBuffer{};
  l.gc = gc;
  l.codes = std::move(codes);
  l.cscales = std::move(scales);
  return true;
}

// A cut AFFINE share (a g64 pack, w8 or w4) into its tier's layout, as
// i8_linear_ makes a whole one's: a w8 share converted once (in place of
// its pack), a w4 one kept as stored and converted per projection unless
// the engine holds w4 layouts (Config::i8_hold_w4; a rank's stage
// decides it on the share's growth, tp_held_bytes asked both ways). Left
// as cut, a share ran every projection through the dequant and bf16 GEMM
// -- MEASURED before this, on the M5 Ultra: a compressed checkpoint's
// rank at ~100 TF/s against its layout's ~160, an 832 x 480 x 124
// split's denoise 18.9 s against 14.3 from the bf16 checkpoint.
bool
MetalMiniMaxH3Transformer::tp_fast_affine_(Linear& l, std::string* err)
{
  const int N = l.n, K = l.k;
  if (_quant_group != 64 || (l.bits != 8 && l.bits != 4) || N <= 0 ||
      K <= 0) {
    return true;
  }
  const int gc = h3_share_group_(*_i8, N, K);
  if (gc <= 0 || !_i8->fast_converts(l.bits, gc)) { return true; }
  if (l.bits == 4 && !_cfg.i8_hold_w4) {
    l.quantized = false;
    l.gc = gc;
    l.pc = true;
    return true;
  }
  const std::size_t cb = (std::size_t)N * K;
  // A w8 share's codes take the layout in place; a w4 one's (nibbles)
  // need a buffer twice their size.
  SharedBuffer wide = l.bits == 8 ? SharedBuffer{}
                                  : _mc->make_shared_buffer(cb);
  const SharedBuffer& codes = l.bits == 8 ? l.codes : wide;
  SharedBuffer scales =
      _mc->make_shared_buffer(I8GemmContext::fast_scale_bytes(N, K, gc));
  if (codes.empty() || scales.empty()) {
    if (err != nullptr) { *err = "no room for its int8 layout"; }
    return false;
  }
  if (!_cvt_stream.valid()) { _cvt_stream = _mc->make_command_stream(); }
  bool ok = false;
  {
    ComputeEncoder e = _cvt_stream.begin_compute();
    ok = _i8->encode_to_fast(e, l.codes, l.scales, l.qbias, codes, scales,
                             gc, N, K, l.bits);
  }
  if (!ok || !_cvt_stream.commit().wait_ok(nullptr)) {
    if (err != nullptr) { *err = "its int8 layout could not be made"; }
    return false;
  }
  l.quantized = false;
  l.scales = SharedBuffer{};
  l.qbias = SharedBuffer{};
  l.gc = gc;
  if (l.bits != 8) { l.codes = std::move(wide); }
  l.cscales = std::move(scales);
  return true;
}

bool
MetalMiniMaxH3Transformer::tp_buffer_(SharedBuffer& b, std::size_t bytes,
                                      bool band)
{
  if (b.byte_size() >= bytes) { return true; }
  // Grown, to the floor where one is set (set_tp_exchange_floor): a
  // buffer replaced is forgotten and its successor registered anew by
  // the transport, which a device allows only so often. A band's buffer
  // at a band's floor: the widest sample's rows would be eight of them.
  bytes = std::max(bytes, band ? _tp_band_floor_bytes : _tp_floor_bytes);
  if (!b.empty() && _tp_pipe != nullptr) { _tp_pipe->forget(b); }
  b = SharedBuffer{};
  b = _mc->make_shared_buffer(bytes);
  return !b.empty();
}

// A ConvRot weight's row scales as the token GEMM reads them: f32, one a
// row -- a per-tensor scale repeated. Empty when they cannot be read.
SharedBuffer
MetalMiniMaxH3Transformer::convrot_row_scales_(const MetalLlamaWeights& src,
                                               const fp8::Weight& fw, int N)
{
  std::vector<float> v;
  if (!fp8::read_scale(src, fw, (std::size_t)N, &v, nullptr) || v.empty()) {
    return {};
  }
  if (v.size() == 1) { v.assign((std::size_t)N, v[0]); }
  if (v.size() != (std::size_t)N) { return {}; }
  SharedBuffer b = _mc->make_shared_buffer(v.size() * sizeof(float));
  if (b.empty()) { return {}; }
  std::memcpy(b.contents(), v.data(), v.size() * sizeof(float));
  return b;
}

MetalMiniMaxH3Transformer::Linear
MetalMiniMaxH3Transformer::i8_linear_(WeightSet& ws, const std::string& nm,
                                      Retain r)
{
  if (!_i8_layout || !_i8) { return Linear{}; }
  const MetalLlamaWeights& src = ws.src();
  // A DRAW THINGS i8x weight on the unrotated token tier: its codes and
  // row scales are that layout as stored, so nothing is quantized again
  // and a streamed block refills them by name. (Rotated, it is quantized
  // from its dequantized `.weight` below, like a dense checkpoint.)
  const auto* xi = src.info(nm + ".i8x");
  if (xi != nullptr && xi->shape.size() == 2 &&
      src.info(nm + ".i8x_scales") != nullptr &&
      _i8->fast_group((int)xi->shape[1]) == I8GemmContext::kTokenGroup &&
      !_i8->token_rotated()) {
    const int N = (int)xi->shape[0], K = (int)xi->shape[1];
    const std::string cn = nm + ".i8x", sn = nm + ".i8x_scales";
    Linear l;
    l.gc = I8GemmContext::kTokenGroup;
    l.n = N;
    l.k = K;
    l.i8x = true;
    if (r == Retain::Streamed) {
      l.codes = ws.stream_tensor(cn, _mc, WeightSet::Residency::Copied);
      l.cscales = ws.stream_derived(
          [&]() { return i8x_scales_f32_(src, _mc, sn); });
    } else {
      const std::size_t cb = (std::size_t)N * K, sb = (std::size_t)N * 4;
      SharedBuffer both = ws.derived(
          std::string("h3-i8/i8x|") + cn, [&]() -> SharedBuffer {
            SharedBuffer sc = i8x_scales_f32_(src, _mc, sn);
            SharedBuffer out = _mc->make_shared_buffer(cb + sb);
            if (sc.empty() || out.empty() ||
                !src.read_into(cn, out.contents(), cb)) {
              return {};
            }
            std::memcpy(static_cast<std::uint8_t*>(out.contents()) + cb,
                        sc.contents(), sb);
            return out;
          });
      if (!both.empty()) {
        l.codes = both.subview(0, cb);
        l.cscales = both.subview(cb, sb);
      }
    }
    if (l.codes.empty() || l.cscales.empty()) { return Linear{}; }
    return l;
  }
  // ComfyUI's int8 CONVROT -- and its W4A8 -- on the TOKEN tier, as
  // stored: the codes already ARE the token layout (int8 per output row
  // over all of K) in ConvRot's basis, so the activation is rotated alike
  // (I8GemmContext::quantize_token_convrot) and nothing is converted; a
  // W4A8 weight's nibbles become those codes per GEMM (gemm_).
  // VPIPE_H3_CONVROT_NATIVE=0 keeps them widened per GEMM, for an A/B.
  if (const fp8::Weight* fw = _f8.find(nm + ".weight");
      fw != nullptr && fw->rot_group == 256 &&
      (fw->format == fp8::Format::kI8 || fw->format == fp8::Format::kW4A8) &&
      _i8->convrot_available() &&
      !(std::getenv("VPIPE_H3_CONVROT_NATIVE") != nullptr &&
        std::atoi(std::getenv("VPIPE_H3_CONVROT_NATIVE")) == 0)) {
    const auto* wi = src.info(nm + ".weight");
    const bool w4 = fw->format == fp8::Format::kW4A8;
    const int N = wi != nullptr && wi->shape.size() == 2 ? (int)wi->shape[0]
                                                          : 0;
    const int K = wi != nullptr && wi->shape.size() == 2
                      ? (int)wi->shape[1] * (w4 ? 2 : 1)
                      : 0;
    if (N >= 16 && N % 4 == 0 && K % 256 == 0 &&
        _i8->fast_group(K) == I8GemmContext::kTokenGroup) {
      Linear l;
      l.gc = I8GemmContext::kTokenGroup;
      l.n = N;
      l.k = K;
      l.cr = fw->rot_group;
      l.cr_w4 = w4;
      const auto res = kept_residency_(_stream_blocks, _wire.on());
      l.codes = r == Retain::Streamed
                    ? ws.stream_tensor(nm + ".weight", _mc, res)
                    : ws.tensor(nm + ".weight", _mc, res);
      l.cscales = convrot_row_scales_(src, *fw, N);
      if (w4) {
        l.f8_qgroup = fw->qgroup;
        l.f8_srel = r == Retain::Streamed
                        ? ws.stream_tensor(fw->s_rel, _mc, res)
                        : ws.tensor(fw->s_rel, _mc, res);
        if (!fw->codebook.empty()) {
          l.f8_cb = _mc->make_shared_buffer(16 * sizeof(float));
          if (l.f8_cb.empty() ||
              !src.read_into(fw->codebook, l.f8_cb.contents(),
                             16 * sizeof(float))) {
            return Linear{};
          }
        }
        if (l.f8_srel.empty() || !_fn_w4a8_i8.valid()) { return Linear{}; }
      }
      if (l.codes.empty() || l.cscales.empty()) { return Linear{}; }
      return l;
    }
  }
  // Anything else is CONVERTED: once, into the entry a kept block holds,
  // straight from the source (a read, so no bf16 copy stays beside it);
  // or, a STREAMED block, after every refill out of what the slot holds
  // (Linear::ds / ps), so a streamed block runs the tier a preloaded one
  // runs. The conversion is a weight pass at the quantizers' rate (~0.1
  // ms a [12288, 4096] weight on an M5 Ultra) against a block's GEMMs at
  // video geometry, so it is paid per refill without regret.
  const auto* ci = src.info(nm + ".weight");
  if (ci == nullptr || ci->shape.size() != 2 ||
      _f8.find(nm + ".weight") != nullptr) {
    return Linear{};
  }
  const auto* si = src.info(nm + ".scales");
  const bool pack = _quant_bits > 0 && si != nullptr && si->shape.size() == 2;
  const int N = (int)ci->shape[0];
  const int K = pack ? (int)(si->shape[1] * _quant_group) : (int)ci->shape[1];
  // g64 packs, w8 or w4.
  const int bits =
      pack && K > 0 ? (int)(ci->shape[1] * 32 / (long)K) : 0;
  if (pack && (_quant_group != 64 || (bits != 8 && bits != 4) ||
               ci->shape[1] * 32 != (long)K * bits)) {
    return Linear{};
  }
  const int gc = _i8->fast_group(K);
  if (gc <= 0 || N < 16 ||
      (gc == I8GemmContext::kTokenGroup && (N % 4) != 0) ||
      (pack && !_i8->fast_converts(bits, gc))) {
    return Linear{};
  }
  // A W4 PACK KEPT AS STORED unless the engine says the box has room
  // for its layout (Config::i8_hold_w4): the layout is twice its size,
  // so gemm_ converts it into the context's scratch before each
  // projection (I8GemmContext::encode_to_fast_scratch). (A streamed one
  // is handled below: it is never cached.)
  if (pack && bits == 4 && !_cfg.i8_hold_w4 && r == Retain::Cached) {
    Linear l;
    l.gc = gc;
    l.n = N;
    l.k = K;
    l.bits = 4;
    l.pc = true;
    l.codes = ws.tensor(nm + ".weight", _mc,
                        kept_residency_(_stream_blocks, _wire.on()));
    l.scales = weight_(ws, nm + ".scales", r);
    l.qbias = weight_(ws, nm + ".biases", r);
    if (l.codes.empty() || l.scales.empty() || l.qbias.empty()) {
      return Linear{};
    }
    return l;
  }
  const std::size_t cb = (std::size_t)N * K;
  const std::size_t sb = I8GemmContext::fast_scale_bytes(N, K, gc);
  if (r == Retain::Streamed) {
    Linear l;
    l.gc = gc;
    l.n = N;
    l.k = K;
    if (pack && bits == 4) {
      // A slot holds a w4 pack as stored, converted per projection; a
      // promotion holds its layout where the engine says (keep_block_).
      l.bits = 4;
      l.pc = true;
    } else if (pack) {
      l.bits = 8;
      l.ps = true;
    } else {
      l.ds = true;
      l.w = weight_(ws, nm + ".weight", r);
      l.codes = _mc->make_shared_buffer(cb);
    }
    if (pack) {
      l.codes = ws.stream_tensor(nm + ".weight", _mc,
                                 WeightSet::Residency::Copied);
      l.scales = weight_(ws, nm + ".scales", r);
      l.qbias = weight_(ws, nm + ".biases", r);
      if (l.scales.empty() || l.qbias.empty()) { return Linear{}; }
    }
    if (!l.pc) { l.cscales = _mc->make_shared_buffer(sb); }
    if (l.codes.empty() || (!l.pc && l.cscales.empty()) ||
        (l.ds && l.w.empty())) {
      return Linear{};
    }
    if (!l.pc) {
      CommandStream st = _mc->make_command_stream();
      bool ok = false;
      {
        ComputeEncoder e = st.begin_compute();
        ok = encode_fast_(e, l);
      }
      if (!ok || !st.commit().wait_ok(nullptr)) { return Linear{}; }
    }
    return l;
  }
  const std::string key = std::string("h3-i8/") + _i8->layout_tag(gc) +
                          (pack ? (bits == 8 ? "w8|" : "w4|") : "bf|") +
                          nm;
  SharedBuffer both = ws.derived(key, [&]() -> SharedBuffer {
    SharedBuffer out = _mc->make_shared_buffer(cb + sb);
    if (out.empty()) { return {}; }
    SharedBuffer c, sc, b, w;
    if (pack) {
      c = ws.read(nm + ".weight", _mc, WeightSet::Residency::Copied);
      sc = to_bf16_(src, _mc, nm + ".scales");
      b = to_bf16_(src, _mc, nm + ".biases");
      if (c.empty() || sc.empty() || b.empty()) { return {}; }
    } else {
      w = to_bf16_(src, _mc, nm + ".weight");
      if (w.empty()) { return {}; }
    }
    CommandStream st = _mc->make_command_stream();
    bool ok = false;
    {
      ComputeEncoder e = st.begin_compute();
      ok = pack ? _i8->encode_to_fast(e, c, sc, b, out.subview(0, cb),
                                      out.subview(cb, sb), gc, N, K, bits)
                : _i8->encode_quant_fast(e, w, out.subview(0, cb),
                                         out.subview(cb, sb), gc, N, K);
    }
    return ok && st.commit().wait_ok(nullptr) ? std::move(out)
                                              : SharedBuffer{};
  });
  if (both.empty()) { return Linear{}; }
  Linear l;
  l.gc = gc;
  l.n = N;
  l.k = K;
  l.codes = both.subview(0, cb);
  l.cscales = both.subview(cb, sb);
  if (l.codes.empty() || l.cscales.empty()) { return Linear{}; }
  return l;
}

bool
MetalMiniMaxH3Transformer::encode_fast_(ComputeEncoder& e, Linear& l) const
{
  if (!l.ds && !l.ps) { return true; }
  if (_i8 == nullptr || l.codes.empty() || l.cscales.empty()) {
    return false;
  }
  // The same calls, at the same group, the preloaded entry is built with.
  if (l.ds) {
    return !l.w.empty() &&
           _i8->encode_quant_fast(e, l.w, l.codes, l.cscales, l.gc, l.n,
                                  l.k);
  }
  return !l.scales.empty() && !l.qbias.empty() &&
         _i8->encode_to_fast(e, l.codes, l.scales, l.qbias, l.codes,
                             l.cscales, l.gc, l.n, l.k);
}

std::size_t
MetalMiniMaxH3Transformer::streamed_holding_bytes() const
{
  if (!_stream_blocks) { return 0; }
  // The factors kept with promoted blocks are the adapter file's own
  // claim's (it books every factor), so they are not counted twice.
  std::size_t n = _resid.bytes() - std::min(_lora_kept, _resid.bytes()) +
                  slot_bytes() + _final_adaln_tab.byte_size();
  for (const SharedBuffer& t : _adaln_tab) { n += t.byte_size(); }
  // A rank's refiner projections are cut out of uncached reads.
  if (_cfg.tp.active()) { n += tp_cut_bytes_(_refiner); }
  // Config::flash: the banded q|k|v pairs -- on a rank, every pair, cut
  // to its share -- are buffers of the model's own (load_lowrank_).
  n += _lr_banded_bytes;
  return n;
}

std::size_t
MetalMiniMaxH3Transformer::held_bytes() const
{
  std::size_t n = _ws ? _ws->stats().bytes : 0;
  // On the host, f32: the timestep MLP (time_embed_), the rotary
  // frequencies, a pruned DiT's curve table.
  for (const std::vector<float>* v :
       {&_time_in_w, &_time_in_b, &_time_out_w, &_time_out_b, &_inv_freq,
        &_adaln_t_table, &_end_in_w, &_end_in_b, &_end_out_w,
        &_end_out_b}) {
    n += v->size() * sizeof(float);
  }
  if (_stream_blocks) { return n + streamed_holding_bytes(); }
  // Config::flash: the banded q|k|v pairs are buffers of the model's own
  // (load_lowrank_), not the set's entries; the plain pairs are -- on a
  // rank, none are: every pair is cut into a buffer of its own.
  n += _lr_banded_bytes;
  n += _final_adaln_tab.byte_size();
  for (const SharedBuffer& t : _adaln_tab) { n += t.byte_size(); }
  // A rank's projections are cut out of uncached reads: its own buffers,
  // which the set never sees. (A preload's are the set's entries.)
  if (_cfg.tp.active()) {
    n += tp_cut_bytes_(_blocks) + tp_cut_bytes_(_refiner);
  }
  return n;
}

std::size_t
MetalMiniMaxH3Transformer::tp_cut_bytes_(const std::vector<Block>& v)
{
  std::size_t n = 0;
  for (const Block& b : v) {
    for (const Linear* l : {&b.qkv, &b.out, &b.fc1, &b.fc2}) {
      n += l->w.byte_size() + l->codes.byte_size() + l->scales.byte_size() +
           l->qbias.byte_size() + l->cscales.byte_size();
    }
  }
  return n;
}

namespace {

// The block a tensor of a main stack (`blocks.<i>.`, diffusers'
// `transformer_blocks.<i>.`) or of the refiner (`token_refiner.blocks.
// <i>.`, `token_refiner.refiner_blocks.<i>.`) belongs to; -1 for the
// trunk's.
int
h3_block_of_(const std::string& n, bool* refiner)
{
  *refiner = n.rfind("token_refiner.", 0) == 0;
  for (const char* p : {"blocks.", "transformer_blocks.",
                        "token_refiner.blocks.",
                        "token_refiner.refiner_blocks."}) {
    const std::size_t k = std::strlen(p);
    if (n.compare(0, k, p) != 0 || k >= n.size() ||
        std::isdigit((unsigned char)n[k]) == 0) {
      continue;
    }
    return std::atoi(n.c_str() + k);
  }
  return -1;
}

}  // namespace

std::size_t
MetalMiniMaxH3Transformer::tp_held_bytes(const std::string& dit_dir,
                                         const Config& c, int bake_rows,
                                         MetalCompute* mc,
                                         std::size_t* floor)
{
  if (floor != nullptr) { *floor = 0; }
  if (!c.tp.active()) { return 0; }
  // The directory load() opens, a model's root resolved to its DiT.
  auto wts = MetalLlamaWeights::open_model(
      resolve_dit_dir(dit_dir, c.partition));
  if (!wts) { return 0; }
  const MetalLlamaWeights& src = *wts;
  // The int8 layout as load() decides it, on a context made as it makes
  // one: no matrix cores, or the ANE tier asked, and the shares stay as
  // cut.
  const std::unique_ptr<I8GemmContext> i8 =
      mc != nullptr ? h3_i8_context_(mc, c) : nullptr;
  const bool layout = h3_i8_layout_(i8.get(), c);
  const int H = c.hidden;
  const int I = c.tp.n_heads * c.head_dim, F = c.tp.n_ffn;
  // What each projection's share holds, and every tensor it consumes:
  // a main block's into its own sum (the floor takes two of them), the
  // rest -- trunk, refiner -- into `held`.
  std::vector<std::string> taken;
  std::size_t held = 0;
  std::vector<std::size_t> blk((std::size_t)std::max(c.n_layers, 0), 0);
  // HyperFlow H3 Flash's low-rank pair for a projection (its down's rank,
  // 0 for none): q|k|v's three, banded at the widest part's.
  auto pair_rank = [&](const std::string& pre) {
    const auto* d = src.info(pre + ".down.weight");
    return d != nullptr && d->shape.size() == 2 ? (int)d->shape[0] : 0;
  };
  auto proj = [&](const std::string& nm, TpCut cut, int K, bool main,
                  std::size_t& to) {
    const TpPart part = tp_part_of_(c, cut);
    int n = 0;
    for (const auto& [a, b] : part.rows) { n += b - a; }
    const int Ks = part.k1 > 0 ? part.k1 - part.k0 : K;
    // Config::flash: a main block's pair, resident from load (held, not a
    // streamed block's), cut as load_lowrank_ cuts it -- a row cut keeps
    // the down whole and the up's share rows, a column cut the down's
    // share columns and the up whole. bf16 whatever the tier.
    if (c.flash && main) {
      if (cut == TpCut::kQkv) {
        // `<block>attn.`: the name less "qkv_proj".
        const std::string pre = nm.substr(0, nm.size() - 8);
        int pr = 0;
        for (const char* q : {"q_proj", "k_proj", "v_proj"}) {
          pr = std::max(pr, pair_rank(pre + q));
        }
        if (pr > 0) {
          for (const char* q : {"q_proj", "k_proj", "v_proj"}) {
            taken.push_back(pre + q + ".");
          }
          held += (std::size_t)3 * pr * K * 2 + (std::size_t)n * pr * 2;
          return;
        }
      } else if (const int r = pair_rank(nm); r > 0) {
        taken.push_back(nm + ".");
        held += part.k1 > 0
                    ? (std::size_t)r * Ks * 2 + (std::size_t)part.N * r * 2
                    : (std::size_t)r * K * 2 + (std::size_t)n * r * 2;
        return;
      }
    }
    const std::size_t whole = (std::size_t)part.N * (std::size_t)K;
    const std::size_t share = (std::size_t)n * (std::size_t)Ks;
    const auto parts = minimax_h3::assembled_parts(src, nm);
    for (const auto& pt : parts) { taken.push_back(pt.layer + "."); }
    taken.push_back(nm + ".");
    const auto* wi = src.info(nm + ".weight");
    const auto* si = src.info(nm + ".scales");
    const auto* bi = src.info(nm + ".biases");
    if (parts.empty() && wi != nullptr && si != nullptr && bi != nullptr &&
        si->shape.size() == 2 && si->shape[1] > 0 && whole > 0) {
      // An affine pack keeps its codes, cut: bits from the codes' bytes,
      // the group from the scales' width; scales and biases 2 bytes.
      const std::size_t bits = (std::size_t)wi->nbytes * 8 / whole;
      const std::size_t g =
          std::max<std::size_t>((std::size_t)K / (std::size_t)si->shape[1],
                                1);
      // On a main block a g64 share takes its tier's layout as tp_fast_
      // makes it: a w8 one converted, a w4 one only where w4 layouts are
      // held (else converted per projection, its pack kept).
      const int gc = main && layout && g == 64 && (bits == 8 || bits == 4)
                         ? h3_share_group_(*i8, n, Ks)
                         : 0;
      const bool conv = gc > 0 && i8->fast_converts((int)bits, gc) &&
                        (bits == 8 || c.i8_hold_w4);
      to += conv ? h3_fast_share_bytes_(*i8, n, Ks)
                 : share * bits / 8 + 2 * (share / g) * 2;
      return;
    }
    // One-byte codes held as stored (tp_linear_): an FP8 weight on any
    // block and tier, and ComfyUI's int8 ConvRot -- read as stored on a
    // main block's Per Token layout, widened per GEMM anywhere else. A
    // byte an element of the share, a float a row (a whole weight's one
    // scale is kept as one: booked a row at a time all the same, a few
    // KB over).
    if (wi != nullptr &&
        (wi->dtype == "I8" || wi->dtype == "F8_E4M3" ||
         wi->dtype == "F8_E5M2")) {
      to += share + (std::size_t)n * sizeof(float);
      return;
    }
    // Dense: the share in bf16, or its tier's layout on a main block.
    const std::size_t fast =
        main && layout ? h3_fast_share_bytes_(*i8, n, Ks) : 0;
    to += fast > 0 ? fast : share * 2;
  };
  auto block = [&](const std::string& pfx, bool main, std::size_t& to) {
    proj(pfx + "attn.qkv_proj", TpCut::kQkv, H, main, to);
    proj(pfx + "attn.out_proj", TpCut::kOut, I, main, to);
    proj(pfx + "mlp.fc1", TpCut::kFc1, H, main, to);
    proj(pfx + "mlp.fc2", TpCut::kFc2, F, main, to);
  };
  for (int i = 0; i < c.n_layers; ++i) {
    block(blk_("blocks.", i, ""), true, blk[(std::size_t)i]);
  }
  for (int i = 0; i < c.n_refiner; ++i) {
    block(blk_("token_refiner.blocks.", i, ""), false, held);
  }
  // The rest: the trunk, every norm and q / k gamma, the refiner's own
  // -- but the AdaLN projections, and blocks past the config's -- in
  // bf16 (weight_ / linear_ narrow F32 and F16), but what goes to the
  // HOST in f32: the timestep MLP and the rotary frequencies.
  auto consumed = [&](const std::string& nm) {
    for (const std::string& pre : taken) {
      if (nm.compare(0, pre.size(), pre) == 0) { return true; }
    }
    return false;
  };
  for (const std::string& nm : src.tensor_names()) {
    if (consumed(nm)) { continue; }
    bool refiner = false;
    const int L = h3_block_of_(nm, &refiner);
    if (L >= (refiner ? c.n_refiner : c.n_layers)) { continue; }
    const auto* ti = src.info(nm);
    if (ti == nullptr) { continue; }
    if (nm.find(".adaln_proj.") != std::string::npos ||
        nm.rfind("norm_out.linear", 0) == 0) {
      // PRUNED (its own file's curve), every rank holds the AdaLN
      // projections whole, as stored, in the trunk (load()'s `held`);
      // they are never baked, so no tables below. Flash reads them from
      // the stock DiT (curve_from), a set of its own.
      if (c.pruned() && c.curve_from.empty() &&
          nm.find(".adaln_proj.linear.") != std::string::npos) {
        held += (std::size_t)ti->nbytes;
      }
      continue;
    }
    std::size_t n = 1;
    for (auto d : ti->shape) { n *= (std::size_t)d; }
    const bool host = nm.rfind("time_embedder.", 0) == 0 ||
                      nm.rfind("endpoint_time_embedder.", 0) == 0 ||
                      nm == "rope.inv_freq" || nm == "adaln_t_table";
    const bool wide = ti->dtype == "BF16" || ti->dtype == "F16" ||
                      ti->dtype == "F32";
    const std::size_t b = host   ? n * sizeof(float)
                          : wide ? n * 2
                                 : (std::size_t)ti->nbytes;
    (!refiner && L >= 0 ? blk[(std::size_t)L] : held) += b;
  }
  if (!c.pruned()) { held += adaln_table_bytes_for(c, bake_rows); }
  // Streaming, a rank holds no main block but the one a forward runs and
  // the one read under it (the per-block path: a rank's blocks are cuts,
  // never a slot's refill), so its floor is the rest and the two largest.
  if (floor != nullptr) {
    std::vector<std::size_t> top = blk;
    std::sort(top.begin(), top.end(), std::greater<std::size_t>());
    *floor = held;
    for (std::size_t i = 0; i < top.size() && i < 2; ++i) {
      *floor += top[i];
    }
  }
  for (const std::size_t b : blk) { held += b; }
  return held;
}

std::size_t
MetalMiniMaxH3Transformer::release_idle_slots()
{
  // Slots or not: a stack streamed on the per-block path (a rank's, or
  // VPIPE_H3_NO_SLOTS) has none to give back, but its adapters' streamed
  // set still goes once every block is kept.
  if (!_stream_blocks || _blocks.size() != (std::size_t)_cfg.n_layers) {
    return 0;
  }
  for (const Block& b : _blocks) {
    if (b.qkv.empty()) { return 0; }
  }
  std::size_t freed = slot_bytes();
  _slot[0] = Block{};
  _slot[1] = Block{};
  _slots_ready = false;
  _slot_pair = false;
  // ...and the set a streamed block's adapter factors were read into:
  // every kept block holds its own (keep_lora_), and fill_lora_ makes the
  // set again should one be given back.
  for (BlockLora& bl : _lora_stream) {
    for (auto m : kLoraMembers) {
      freed += (bl.*m).a.byte_size() + (bl.*m).b.byte_size();
      (bl.*m).a = metal_compute::SharedBuffer{};
      (bl.*m).b = metal_compute::SharedBuffer{};
    }
  }
  _lora_stream_layer = -1;
  if (freed > 0 && _mc != nullptr && _mc->session() != nullptr) {
    _mc->session()->log_debug(fmt(
        "MetalMiniMaxH3Transformer: all {} blocks resident -- the slot "
        "pair and the adapter factors' streamed set ({} MB) are released",
        _cfg.n_layers, freed >> 20));
  }
  return freed;
}

std::size_t
MetalMiniMaxH3Transformer::kept_block_bytes_(const Block& b) const
{
  const bool hold = _cfg.i8_hold_w4 && _i8 != nullptr;
  auto kl = [&](const Linear& l) -> std::size_t {
    // A resident low-rank pair (Config::flash) is held already; the
    // slot's stale buffers under it are not what promotion keeps.
    if (l.lr != nullptr) { return 0; }
    if (l.pc && hold) {
      return (std::size_t)l.n * l.k +
             I8GemmContext::fast_scale_bytes(l.n, l.k, l.gc);
    }
    if (l.ds || l.ps) {
      return l.codes.byte_size() + l.cscales.byte_size() + l.b.byte_size();
    }
    return l.w.byte_size() + l.b.byte_size() + l.codes.byte_size() +
           l.scales.byte_size() + l.qbias.byte_size() +
           l.f8_scale.byte_size() + l.f8_srel.byte_size() +
           l.f8_cb.byte_size() + l.f8_pq.byte_size() + l.cscales.byte_size();
  };
  return b.n1.byte_size() + b.n2.byte_size() + b.qn.byte_size() +
         b.kn.byte_size() + kl(b.qkv) + kl(b.out) + kl(b.fc1) + kl(b.fc2) +
         kl(b.adaln);
}

bool
MetalMiniMaxH3Transformer::keep_block_(Block& b) const
{
  // Its blocks, kept or streamed (common/memory-owner.h).
  MemoryUseScope blocks_use(MemoryUse::kBlocks);
  // Conversions land in fresh buffers, swapped in after the wait: the
  // encoder reads the pack until then.
  struct Swap {
    Linear* l;
    SharedBuffer codes, cscales;
  };
  std::vector<Swap> swaps;
  CommandStream cs;
  ComputeEncoder ce;
  bool ok = true;
  const bool hold = _cfg.i8_hold_w4 && _i8 != nullptr;
  for (Linear* l : {&b.qkv, &b.out, &b.fc1, &b.fc2}) {
    if (l->ds) {
      l->w = SharedBuffer{};
      l->ds = false;
    }
    if (l->ps) {
      l->scales = SharedBuffer{};
      l->qbias = SharedBuffer{};
      l->ps = false;
    }
    if (l->pc && hold) {
      Swap sw{l, _mc->make_shared_buffer((std::size_t)l->n * l->k),
              _mc->make_shared_buffer(
                  I8GemmContext::fast_scale_bytes(l->n, l->k, l->gc))};
      if (!cs.valid()) {
        cs = _mc->make_command_stream();
        ce = cs.begin_compute();
      }
      if (!sw.codes.empty() && !sw.cscales.empty() && ce.valid() &&
          _i8->encode_to_fast(ce, l->codes, l->scales, l->qbias, sw.codes,
                              sw.cscales, l->gc, l->n, l->k, l->bits)) {
        swaps.push_back(std::move(sw));
      } else {
        ok = false;
      }
    }
  }
  if (cs.valid()) {
    ce.end();
    ok = cs.commit().wait_ok(nullptr) && ok;
    for (Swap& sw : swaps) {
      if (!ok) { break; }
      sw.l->codes = std::move(sw.codes);
      sw.l->cscales = std::move(sw.cscales);
      sw.l->pc = false;
      sw.l->scales = SharedBuffer{};
      sw.l->qbias = SharedBuffer{};
    }
  }
  return ok;
}

namespace {

// The per-row f32 scale of a weight assembled from `parts`, in output-row
// order: each piece's own scale (one value spread over its rows, or its
// rows' values), 1 for a piece that has none. Empty when no piece is
// scaled -- the assembled weight is then plain FP8.
bool
assembled_scale_(const MetalLlamaWeights& src, const fp8::Layout& f8,
                 const std::vector<minimax_h3::Part>& parts,
                 std::vector<float>* out)
{
  out->clear();
  bool any = false;
  for (const auto& p : parts) {
    const fp8::Weight* fw = f8.find(p.layer + ".weight");
    if (fw != nullptr && !fw->scale.empty()) { any = true; }
  }
  if (!any) { return true; }
  for (const auto& p : parts) {
    const fp8::Weight* fw = f8.find(p.layer + ".weight");
    const auto* ti = src.info(p.layer + ".weight");
    if (fw == nullptr || ti == nullptr || ti->shape.empty()) { return false; }
    std::vector<float> v;
    if (!fp8::read_scale(src, *fw, (std::size_t)ti->shape[0], &v, nullptr)) {
      return false;
    }
    for (std::int64_t r = 0; r < p.rows; ++r) {
      out->push_back(v.empty()       ? 1.0f
                     : v.size() == 1 ? v[0]
                                     : v[(std::size_t)(p.row0 + r)]);
    }
  }
  return true;
}

// Exchange the two halves of `b` in place -- the swapped fc1 of the
// diffusers layout, after a whole-tensor refill. Through a bounded
// stack chunk, since a full-size temporary is the half being avoided.
void
swap_halves_(const SharedBuffer& b)
{
  const std::size_t half = b.byte_size() / 2;
  auto* p = static_cast<std::uint8_t*>(b.contents());
  alignas(64) std::uint8_t tmp[1 << 16];
  for (std::size_t o = 0; o < half; o += sizeof(tmp)) {
    const std::size_t n = std::min(sizeof(tmp), half - o);
    std::memcpy(tmp, p + o, n);
    std::memcpy(p + o, p + half + o, n);
    std::memcpy(p + half + o, tmp, n);
  }
}

}  // namespace

MetalMiniMaxH3Transformer::Linear
MetalMiniMaxH3Transformer::assemble_(
    WeightSet& ws, const std::string& nm,
    const std::vector<minimax_h3::Part>& parts, bool bias, Retain r)
{
  const MetalLlamaWeights& src = ws.src();
  // Every piece has to be a matrix of one width, and the rows it lends
  // have to exist.
  // K the pieces' stored width; KL their values' (an NVFP4 piece's
  // nibbles are half its row).
  std::int64_t rows = 0, K = -1, KL = -1;
  fp8::Format f = fp8::Format::kNone;
  bool all_f8 = true;
  for (const auto& p : parts) {
    const auto* ti = src.info(p.layer + ".weight");
    if (ti == nullptr || ti->shape.size() != 2 ||
        p.row0 < 0 || p.rows <= 0 || p.row0 + p.rows > ti->shape[0] ||
        (K >= 0 && ti->shape[1] != K)) {
      return Linear{};
    }
    K = ti->shape[1];
    rows += p.rows;
    // int8 pieces are assembled dense (to_bf16_ decodes each with its
    // rotation): stacked codes would mix their scales and groups. So are
    // NVFP4 pieces (a ModelOpt export of the diffusers layout's split
    // q / k / v): each widened on the host, the product bf16.
    const fp8::Weight* fw = _f8.find(p.layer + ".weight");
    // W4A8 pieces are not assembled: their nibble rows are half a row,
    // and no layout stores it in pieces.
    if (fw != nullptr && fw->format == fp8::Format::kW4A8) {
      return Linear{};
    }
    if (fw != nullptr && fw->format == fp8::Format::kNVFP4) {
      KL = fp8::logical_cols(*fw, K);
    }
    if (fw == nullptr || fw->format == fp8::Format::kI8 ||
        fw->format == fp8::Format::kNVFP4 ||
        (f != fp8::Format::kNone && fw->format != f)) {
      all_f8 = false;
    } else {
      f = fw->format;
    }
  }
  // FP8 codes stacked, or bf16: one element's bytes, and the piece's
  // bytes as this weight stores them.
  const std::size_t elt = all_f8 ? 1 : 2;
  const std::size_t row_bytes =
      (std::size_t)(all_f8 || KL < 0 ? K : KL) * elt;
  auto build = [&]() -> SharedBuffer {
    SharedBuffer d = _mc->make_shared_buffer((std::size_t)rows * row_bytes);
    if (d.empty()) { return {}; }
    auto* dp = static_cast<std::uint8_t*>(d.contents());
    std::size_t off = 0;
    for (const auto& p : parts) {
      // Read, not tensor(): the piece is CONSUMED into the assembly, and
      // caching it would keep a second copy beside the product.
      SharedBuffer piece =
          all_f8 ? ws.read(p.layer + ".weight", _mc,
                           WeightSet::Residency::Copied)
                 : to_bf16_(src, _mc, p.layer + ".weight");
      const std::size_t nb = (std::size_t)p.rows * row_bytes;
      if (piece.empty() ||
          piece.byte_size() < (std::size_t)(p.row0 + p.rows) * row_bytes) {
        return {};
      }
      std::memcpy(dp + off,
                  static_cast<const std::uint8_t*>(piece.contents()) +
                      (std::size_t)p.row0 * row_bytes,
                  nb);
      off += nb;
    }
    return d;
  };
  Linear l;
  const std::string key =
      std::string(all_f8 ? "h3-asm/f8|" : "h3-asm/bf16|") + nm;
  SharedBuffer w = r == Retain::Streamed ? ws.stream_derived(build)
                                         : ws.derived(key, build);
  if (w.empty()) { return Linear{}; }
  if (all_f8) {
    std::vector<float> sc;
    if (!assembled_scale_(src, _f8, parts, &sc)) { return Linear{}; }
    if (!sc.empty()) {
      l.f8_scale = _mc->make_shared_buffer(sc.size() * sizeof(float));
      if (l.f8_scale.empty()) { return Linear{}; }
      std::memcpy(l.f8_scale.contents(), sc.data(), sc.size() * sizeof(float));
      l.f8_per_row = true;
    }
    l.codes = std::move(w);
    l.f8    = f;
  } else {
    l.w = std::move(w);
  }
  // No H3 projection stored in pieces carries a bias; one that did would
  // need its pieces assembled too, and is refused rather than dropped.
  if (bias) {
    for (const auto& p : parts) {
      if (src.has(p.layer + ".bias")) { return Linear{}; }
    }
  }
  return l;
}

bool
MetalMiniMaxH3Transformer::refill_linear_(WeightSet& ws,
                                          const std::string& nm, Linear& l)
{
  const MetalLlamaWeights& src = ws.src();
  const auto parts = minimax_h3::assembled_parts(src, nm);
  if (parts.empty()) {
    if (!l.is_fp8() || l.codes.empty()) { return false; }
    // One FP8 tensor: the codes as they sit, the scale beside them.
    if (refill_streamed_tensor(ws, nm + ".weight", l.codes,
                               RefillDst::kRaw) != Refill::kFilled) {
      return false;
    }
    if (!l.f8_scale.empty()) {
      const fp8::Weight* fw = _f8.find(nm + ".weight");
      const auto* ti = src.info(nm + ".weight");
      std::vector<float> v;
      if (fw == nullptr || ti == nullptr || ti->shape.empty() ||
          !fp8::read_scale(src, *fw, (std::size_t)ti->shape[0], &v,
                           nullptr) ||
          v.size() * sizeof(float) != l.f8_scale.byte_size()) {
        return false;
      }
      std::memcpy(l.f8_scale.contents(), v.data(), l.f8_scale.byte_size());
    }
    // NVFP4's AWQ scale is the layer's: a slot holds another layer's
    // after a refill, so it is read again.
    if (l.f8 == fp8::Format::kNVFP4 && !l.f8_pq.empty()) {
      const fp8::Weight* fw = _f8.find(nm + ".weight");
      bool pok = false;
      SharedBuffer pq = fw != nullptr
                            ? fp8::pre_quant_buffer(src, *fw, _mc, &pok)
                            : SharedBuffer{};
      if (!pok || pq.byte_size() != l.f8_pq.byte_size()) { return false; }
      std::memcpy(l.f8_pq.contents(), pq.contents(), pq.byte_size());
    }
    if (l.f8 == fp8::Format::kW4A8 || l.f8 == fp8::Format::kNVFP4) {
      const fp8::Weight* fw = _f8.find(nm + ".weight");
      if (fw == nullptr || l.f8_srel.empty() ||
          refill_streamed_tensor(ws, fw->s_rel, l.f8_srel,
                                 RefillDst::kRaw) != Refill::kFilled ||
          (!l.f8_cb.empty() &&
           !src.read_into(fw->codebook, l.f8_cb.contents(),
                          16 * sizeof(float)))) {
        return false;
      }
    }
    if (!l.b.empty() &&
        refill_streamed_tensor(ws, nm + ".bias", l.b, RefillDst::kBf16) !=
            Refill::kFilled) {
      return false;
    }
    return true;
  }
  if (!l.b.empty()) { return false; }
  // NVFP4 pieces assemble dense, widened on the host (assemble_): no
  // raw refill reaches them, so the whole Linear is rebuilt.
  for (const auto& p : parts) {
    const fp8::Weight* fw = _f8.find(p.layer + ".weight");
    if (fw != nullptr && fw->format == fp8::Format::kNVFP4) { return false; }
  }
  const bool f8 = l.is_fp8();
  SharedBuffer& dst = f8 ? l.codes : l.w;
  if (dst.empty()) { return false; }
  const RefillDst as = f8 ? RefillDst::kRaw : RefillDst::kBf16;
  const auto* t0 = src.info(parts[0].layer + ".weight");
  if (t0 == nullptr || t0->shape.size() != 2) { return false; }
  const std::size_t row_bytes = (std::size_t)t0->shape[1] * (f8 ? 1 : 2);
  // The two assemblies this layout has: DISTINCT whole tensors stacked
  // (qkv), each refilled straight into its rows; and ONE tensor's halves
  // exchanged (fc1), refilled whole and swapped where it lies.
  const bool swapped = parts.size() == 2 &&
                       parts[0].layer == parts[1].layer &&
                       parts[1].row0 == 0 && parts[0].row0 == parts[1].rows &&
                       parts[0].rows == parts[1].rows;
  if (swapped) {
    if (refill_streamed_tensor(ws, parts[0].layer + ".weight", dst, as) !=
        Refill::kFilled) {
      return false;
    }
    swap_halves_(dst);
  } else {
    std::size_t off = 0;
    for (const auto& p : parts) {
      const auto* ti = src.info(p.layer + ".weight");
      if (ti == nullptr || ti->shape.size() != 2 || p.row0 != 0 ||
          p.rows != ti->shape[0]) {
        return false;
      }
      const std::size_t nb = (std::size_t)p.rows * row_bytes;
      if (off + nb > dst.byte_size() ||
          refill_streamed_tensor(ws, p.layer + ".weight",
                                 dst.subview(off, nb), as) !=
              Refill::kFilled) {
        return false;
      }
      off += nb;
    }
    if (off != dst.byte_size()) { return false; }
  }
  if (f8 && !l.f8_scale.empty()) {
    std::vector<float> sc;
    if (!assembled_scale_(src, _f8, parts, &sc) ||
        sc.size() * sizeof(float) != l.f8_scale.byte_size()) {
      return false;
    }
    std::memcpy(l.f8_scale.contents(), sc.data(), l.f8_scale.byte_size());
  }
  return true;
}

const MetalMiniMaxH3Transformer::Linear*
MetalMiniMaxH3Transformer::fp8_dense_(ComputeEncoder& enc, const Linear& l,
                                      Linear& view, int N, int K)
{
  if (!l.is_fp8()) { return &l; }
  const std::size_t need = (std::size_t)N * (std::size_t)K * 2;
  // The dequant scratch the quantized path widens into, shared the same
  // way: encoded in order into one stream, so each GEMM reads it before
  // the next expansion overwrites it.
  if (_w_deq.empty() || _w_deq.byte_size() < need) {
    _w_deq = _mc->make_shared_buffer(need);
    if (_w_deq.empty()) { _fp8_failed = true; return nullptr; }
  }
  fp8::Codes c;
  c.codes   = &l.codes;
  c.format  = l.f8;
  c.scale   = &l.f8_scale;
  c.per_row = l.f8_per_row;
  c.rot_group = l.f8_rot;
  c.s_rel    = &l.f8_srel;
  c.codebook = &l.f8_cb;
  c.qgroup   = l.f8_qgroup;
  c.nibble_hi = l.f8_nhi;
  c.swizzled  = l.f8_swz;
  c.pre_quant = &l.f8_pq;
  if (!_fp8x.encode(enc, c, _w_deq, (std::size_t)N, (std::size_t)K)) {
    _fp8_failed = true;
    return nullptr;
  }
  // An alias of the scratch (same Metal buffer, retained), not a copy.
  view = Linear{};
  view.w = _w_deq.subview(0, need);
  if (view.w.empty()) { _fp8_failed = true; return nullptr; }
  return &view;
}

// The int8 layout widened into the same dequant scratch, for a shape the
// int8 GEMM declines (under its row floor): the rotation undone, so any
// dense route reads the weight it would have.
const MetalMiniMaxH3Transformer::Linear*
MetalMiniMaxH3Transformer::i8_dense_(ComputeEncoder& enc, const Linear& l,
                                     const SharedBuffer& codes,
                                     const SharedBuffer& cscales,
                                     Linear& view, int N, int K)
{
  const std::size_t need = (std::size_t)N * (std::size_t)K * 2;
  if (_w_deq.empty() || _w_deq.byte_size() < need) {
    _w_deq = _mc->make_shared_buffer(need);
    if (_w_deq.empty()) { return nullptr; }
  }
  if (l.cr > 0) {
    // ConvRot codes: widened as the int8 checkpoint is, the rotation
    // undone (the token layout's own dequant would take Sylvester's).
    fp8::Codes c;
    c.codes = &codes;
    c.format = fp8::Format::kI8;
    c.scale = &cscales;
    c.per_row = true;
    c.rot_group = l.cr;
    if (!_fp8x.encode(enc, c, _w_deq, (std::size_t)N, (std::size_t)K)) {
      return nullptr;
    }
  } else if (_i8 == nullptr ||
             !_i8->encode_dequant_fast(enc, codes, cscales, l.gc, _w_deq, N,
                                       K)) {
    return nullptr;
  }
  view = Linear{};
  view.w = _w_deq.subview(0, need);
  return view.w.empty() ? nullptr : &view;
}

// fc1 in the interleaved gate/up layout, for a block the model KEEPS.
//
// Through derived() with read() sources, and that combination is the
// whole point of the function. A cached tensor stays cached whether or
// not this model still points at it, so transforming one would hold BOTH
// layouts -- 77 MB per block, 3.9 GB over the stack, four times what the
// fused path saves in scratch. read() does not cache, so only the layout
// the model runs on is retained, and derived() means two models over one
// checkpoint still share the one interleave.
//
// Falls back to the plain cached load whenever the checkpoint is not the
// shape this can permute; the caller then takes the split path, which is
// correct, just unfused.
MetalMiniMaxH3Transformer::Linear
MetalMiniMaxH3Transformer::fc1_gu_(WeightSet& ws, const std::string& nm)
{
  const MetalLlamaWeights& src = ws.src();
  const auto* si = src.info(nm + ".scales");
  const auto* ci = src.info(nm + ".weight");
  if (_quant_bits <= 0 || si == nullptr || ci == nullptr ||
      si->shape.size() != 2 || ci->shape.size() != 2) {
    return linear_(ws, nm, false, Retain::Cached);
  }
  const long N = ci->shape[0];
  const long K = si->shape[1] * (long)_quant_group;
  const int  b0 = K > 0 ? (int)(ci->shape[1] * 32 / K) : 0;
  const int  bits = (b0 == 8) ? 8 : 4;
  if (N != 2 * (long)_cfg.ffn || K != (long)_cfg.hidden) {
    return linear_(ws, nm, false, Retain::Cached);
  }
  const int half = (int)N / 2;
  // The key names the transform AND the width, because the bytes differ
  // between a w4 and a w8 checkpoint of the same tensor.
  const std::string key =
      "h3-fc1-gu/w" + std::to_string(bits) + "/g" +
      std::to_string(_quant_group) + "/";
  auto permute = [&](const char* suffix, std::size_t row_bytes) {
    return ws.derived(key + nm + suffix, [&]() -> SharedBuffer {
      // The SOURCE goes through the same conversion weight_() applies,
      // not through a raw read. This checkpoint stores `.scales` and
      // `.biases` as F16 while the forward is bf16, and the two are the
      // same WIDTH -- so a raw read permutes cleanly, matches every size
      // check here, and hands the kernel numbers off by an exponent
      // bias. That is what this cost the first time: the isolated kernel
      // agreed at 3.3e-3 and the real model came out at rel-L2 1.07.
      const auto* si2 = ws.src().info(nm + suffix);
      if (si2 == nullptr) { return {}; }
      SharedBuffer s =
          si2->dtype == "BF16" || si2->dtype == "U32"
              ? ws.read(nm + suffix, _mc, WeightSet::Residency::Copied)
              : to_bf16_(ws.src(), _mc, nm + suffix);
      if (s.empty() || s.byte_size() < (std::size_t)N * row_bytes) {
        return {};
      }
      SharedBuffer d = _mc->make_shared_buffer((std::size_t)N * row_bytes);
      if (d.empty()) { return {}; }
      const auto* sp = static_cast<const std::uint8_t*>(s.contents());
      auto* dp = static_cast<std::uint8_t*>(d.contents());
      for (int j = 0; j < half; ++j) {
        std::memcpy(dp + (std::size_t)(2 * j) * row_bytes,
                    sp + (std::size_t)j * row_bytes, row_bytes);
        std::memcpy(dp + (std::size_t)(2 * j + 1) * row_bytes,
                    sp + (std::size_t)(half + j) * row_bytes, row_bytes);
      }
      return d;
    });
  };
  Linear l;
  l.bits = bits;
  l.codes  = permute(".weight", (std::size_t)K * (std::size_t)bits / 8);
  l.scales = permute(".scales", (std::size_t)K / _quant_group * 2);
  l.qbias  = permute(".biases", (std::size_t)K / _quant_group * 2);
  if (l.codes.empty() || l.scales.empty() || l.qbias.empty()) {
    return linear_(ws, nm, false, Retain::Cached);
  }
  l.quantized = true;
  l.gu_inter  = true;
  return l;
}

// The same permutation for a block already in hand -- the streamed one
// being promoted to resident. Its buffers came from stream_tensor and are
// cached nowhere, so transforming them holds no second copy and there is
// nothing for derived() to share.
//
// fc1's [all gate | all up] rows -> the [g0,u0,g1,u1,...] pairing the
// fused epilogue reads.
//
// Rows are the OUTER dimension of the codes AND of the per-group scales
// and biases, so this is whole-row copies and no quantization group is
// ever split -- which is the whole reason the fusion can be a load-time
// transform instead of a kernel that understands two layouts.
//
// IN PLACE, through the shared cycle walk (shared/riffle-rows.h).
//
// It used to build three fresh buffers and swap them in, which cost a
// whole second copy of fc1 -- the largest weight in a block -- at the
// one moment a promotion is already asking the box for room. That made
// the interleave fail on memory, per block, which is precisely what
// made `gu_inter` vary between blocks and forced _ff_needs_wide to be
// decided globally.
//
// Writing through the buffers is safe HERE and would not be everywhere:
// this is only ever called on a block that promotion has just cloned
// into the resident set, out of stream_tensor sources that are cached
// nowhere. A weight held through tensor()/derived() is shared with
// every other holder of that checkpoint and must never be written
// (VPIPE_WEIGHT_INTEGRITY=1 catches it); nothing on this path is.
//
// The permutation is the same one FLUX.2's ff.linear_in wants -- gate
// rows and up rows woven into pairs -- which is why the walk is shared
// rather than written twice.
bool
MetalMiniMaxH3Transformer::interleave_gu_(Linear& l) const
{
  if (!l.quantized || l.gu_inter || l.codes.empty()) { return false; }
  const int N = 2 * _cfg.ffn, K = _cfg.hidden;
  const std::size_t row_codes = (std::size_t)K * (std::size_t)l.bits / 8;
  const std::size_t row_grp   = (std::size_t)K / (std::size_t)_quant_group;
  if (l.codes.byte_size() < (std::size_t)N * row_codes ||
      l.scales.byte_size() < (std::size_t)N * row_grp * 2 ||
      l.qbias.byte_size() < (std::size_t)N * row_grp * 2) {
    return false;
  }
  // All three checked before any is touched: they only mean something
  // together, and the walk cannot back out once it has started.
  const std::size_t n = (std::size_t)N;
  if (!genai::riffle_rows_ok(l.codes, n)
      || !genai::riffle_rows_ok(l.scales, n)
      || !genai::riffle_rows_ok(l.qbias, n)) {
    return false;
  }
  genai::riffle_rows(l.codes, n);
  genai::riffle_rows(l.scales, n);
  genai::riffle_rows(l.qbias, n);
  l.gu_inter = true;
  return true;
}

bool
MetalMiniMaxH3Transformer::clone_block_(const Block& src, Block& dst,
                                        bool copy_bytes) const
{
  // Its blocks, kept or streamed (common/memory-owner.h).
  MemoryUseScope blocks_use(MemoryUse::kBlocks);
  bool ok = true;
  auto one = [&](const SharedBuffer& s, SharedBuffer& d) {
    if (!ok || s.empty()) { d = SharedBuffer{}; return; }
    d = _mc->make_shared_buffer(s.byte_size());
    if (d.empty()) { ok = false; return; }
    if (copy_bytes) {
      std::memcpy(d.contents(), s.contents(), s.byte_size());
    }
  };
  auto lin = [&](const Linear& s, Linear& d) {
    // A low-rank projection's pair is resident (Config::flash): a
    // promotion keeps the pointer alone -- whatever a slot still holds
    // from an earlier block is not this one's -- a second slot the
    // shapes as well, for the next block with a weight there.
    d.lr = s.lr;
    if (s.lr != nullptr && copy_bytes) {
      Linear keep;
      keep.lr = s.lr;
      d = std::move(keep);
      return;
    }
    d.quantized  = s.quantized;
    d.bits       = s.bits;
    d.gu_inter   = s.gu_inter;
    d.f8         = s.f8;
    d.f8_per_row = s.f8_per_row;
    d.f8_rot     = s.f8_rot;
    d.f8_qgroup  = s.f8_qgroup;
    d.f8_nhi     = s.f8_nhi;
    d.f8_swz     = s.f8_swz;
    d.gc         = s.gc;
    d.cr         = s.cr;
    d.cr_w4      = s.cr_w4;
    d.n          = s.n;
    d.k          = s.k;
    d.i8x        = s.i8x;
    d.pc         = s.pc;
    // A streamed layout's refill sources are the slot's alone: a second
    // slot (shapes only) needs them, a promotion (bytes) keeps the layout
    // without them -- the rest of what it keeps is keep_block_'s.
    d.ds         = s.ds && !copy_bytes;
    d.ps         = s.ps && !copy_bytes;
    static const SharedBuffer kNone;
    const bool src_dead = copy_bytes && s.ds;
    const bool pack_dead = copy_bytes && s.ps;
    one(s.cscales, d.cscales);
    one(src_dead ? kNone : s.w, d.w);
    one(s.b, d.b);
    one(s.codes, d.codes);
    one(pack_dead ? kNone : s.scales, d.scales);
    one(pack_dead ? kNone : s.qbias, d.qbias);
    one(s.f8_scale, d.f8_scale);
    one(s.f8_srel, d.f8_srel);
    one(s.f8_cb, d.f8_cb);
    one(s.f8_pq, d.f8_pq);
  };
  one(src.n1, dst.n1);
  one(src.n2, dst.n2);
  one(src.qn, dst.qn);
  one(src.kn, dst.kn);
  lin(src.qkv, dst.qkv);
  lin(src.out, dst.out);
  lin(src.fc1, dst.fc1);
  lin(src.fc2, dst.fc2);
  lin(src.adaln, dst.adaln);
  if (!ok) { dst = Block{}; }
  return ok;
}

bool
MetalMiniMaxH3Transformer::refill_block_(WeightSet& ws,
                                         const std::string& prefix, Block& b,
                                         bool with_adaln)
{
  bool ok = true;
  int repaired = 0;
  // PER TENSOR, not per block. A tensor a raw read cannot place is
  // rebuilt the way load_block_ builds it, into the slot, and everything
  // around it still takes the fast path.
  //
  // This used to answer for the whole block, and any refusal anywhere
  // turned the slots off FOR THE RUN -- which sent every block of every
  // forward back through per-block allocations. That fallback is the
  // expensive one: it allocates a block's worth of buffers per block per
  // step, and before the reads were made uncached it also left the whole
  // checkpoint in the buffer cache, which is how a 24 GB box ends up
  // swapping without making progress. An old quantized pack whose blocks
  // are not byte-identical to block 0 is exactly the checkpoint that
  // triggered it, and it does not deserve the whole mechanism.
  //
  // `kUnservable` and `kFailed` are repaired the SAME way here, which
  // reads odd until you notice what the repair is: it does not top the
  // buffer up, it builds a new one and replaces it. That is the correct
  // response to a partly-written destination as well as to a dtype no
  // raw read can place -- and it is what makes a slot whose SIZE no
  // longer fits recover, since the replacement is sized from the
  // checkpoint.
  auto one = [&](const std::string& nm, SharedBuffer& dst, bool raw) {
    if (!ok) { return; }
    if (dst.empty()) { return; }          // this slot has no such tensor
    if (refill_streamed_tensor(ws, nm, dst, RefillDst::kBf16) ==
        Refill::kFilled) {
      return;
    }
    // Codes are the checkpoint's own u32 words and are copied; anything
    // else is read as bf16, which is what weight_() delivers.
    SharedBuffer rebuilt =
        raw ? ws.stream_tensor(
                  nm, _mc, kept_residency_(_stream_blocks, _wire.on()))
            : weight_(ws, nm, Retain::Streamed);
    if (rebuilt.empty()) { ok = false; return; }
    dst = std::move(rebuilt);
    ++repaired;
  };
  // The streamed layouts whose products are rebuilt from what was just
  // refilled, all in one command buffer once the reads are in.
  std::vector<Linear*> convert;
  auto lin = [&](const std::string& nm, Linear& l) {
    if (!ok) { return; }
    // Config::flash: this block's projection is a resident low-rank pair
    // -- nothing to read; the slot's own buffers, if any, are kept for
    // the next block that has a weight there.
    l.lr = lowrank_of_(nm);
    if (l.lr != nullptr) { return; }
    // A slot FIRST built from a low-rank block holds no buffers here: a
    // block with a weight in its place is built as load_block_ builds it
    // -- the int8 layout first where the tier asks, so a streamed slot
    // keeps the tier a kept block has -- not refilled into nothing.
    if (l.empty()) {
      const bool adaln = nm.find("adaln_proj") != std::string::npos;
      Linear fresh =
          adaln ? Linear{} : i8_linear_(ws, nm, Retain::Streamed);
      if (fresh.empty()) {
        fresh = linear_(ws, nm, adaln, Retain::Streamed);
      }
      if (fresh.empty()) { ok = false; return; }
      l = std::move(fresh);
      ++repaired;
      return;
    }
    // THE INT8 LAYOUT. A dense weight refills its bf16 source (`ds`), a
    // w8 pack its codes, scales and biases (`ps`) -- both converted after
    // the reads -- and a w4 pack converted per projection its pack as
    // stored (`pc`). Draw Things' own codes refill raw by name and the
    // f32 row scales are rebuilt: small, and a slot that kept them would
    // keep the FIRST block's.
    if (l.gc > 0 && (l.ds || l.ps || l.pc)) {
      if (l.ds) {
        one(nm + ".weight", l.w, /*raw=*/false);
      } else {
        one(nm + ".weight", l.codes, /*raw=*/true);
        one(nm + ".scales", l.scales, /*raw=*/false);
        one(nm + ".biases", l.qbias, /*raw=*/false);
      }
      if (!l.pc) { convert.push_back(&l); }
      return;
    }
    // ConvRot codes as stored (cr): the codes -- or a W4A8 weight's
    // nibbles and relative scales -- refilled raw by name; the row scales
    // and the codebook rebuilt, as Draw Things' are.
    if (l.gc > 0 && l.cr > 0) {
      const fp8::Weight* fw = _f8.find(nm + ".weight");
      if (fw == nullptr ||
          refill_streamed_tensor(ws, nm + ".weight", l.codes,
                                 RefillDst::kRaw) != Refill::kFilled ||
          (l.cr_w4 &&
           refill_streamed_tensor(ws, fw->s_rel, l.f8_srel,
                                  RefillDst::kRaw) != Refill::kFilled)) {
        ok = false;
        return;
      }
      if (!l.f8_cb.empty() &&
          !ws.src().read_into(fw->codebook, l.f8_cb.contents(),
                              16 * sizeof(float))) {
        ok = false;
        return;
      }
      l.cscales = convrot_row_scales_(ws.src(), *fw, l.n);
      if (l.cscales.empty()) { ok = false; }
      return;
    }
    if (l.gc > 0) {
      if (!l.i8x) { ok = false; return; }
      if (refill_streamed_tensor(ws, nm + ".i8x", l.codes,
                                 RefillDst::kRaw) != Refill::kFilled) {
        SharedBuffer rb = ws.stream_tensor(nm + ".i8x", _mc,
                                           WeightSet::Residency::Copied);
        if (rb.empty()) { ok = false; return; }
        l.codes = std::move(rb);
        ++repaired;
      }
      l.cscales = ws.stream_derived([&]() {
        return i8x_scales_f32_(ws.src(), _mc, nm + ".i8x_scales");
      });
      if (l.cscales.empty()) { ok = false; }
      return;
    }
    // The one thing the per-tensor path cannot repair, because it is not
    // a tensor: a Linear whose quantized-ness or bit width has changed
    // under the slot. Rebuild the whole Linear so its buffers and its
    // metadata cannot disagree.
    auto rebuild = [&]() {
      Linear fresh = linear_(ws, nm, !l.b.empty(), Retain::Streamed);
      if (fresh.empty()) { ok = false; return; }
      l = std::move(fresh);
      ++repaired;
    };
    if (!linear_matches_(ws, nm, l)) { rebuild(); return; }
    // FP8, and anything stored in pieces, refill as a whole Linear --
    // codes raw, scale beside them, pieces into their rows -- and are
    // rebuilt whole when any piece cannot be placed.
    if (l.is_fp8() || !minimax_h3::assembled_parts(ws.src(), nm).empty()) {
      if (!refill_linear_(ws, nm, l)) { rebuild(); }
      return;
    }
    if (l.quantized) {
      one(nm + ".weight", l.codes, /*raw=*/true);
      one(nm + ".scales", l.scales, /*raw=*/false);
      one(nm + ".biases", l.qbias, /*raw=*/false);
    } else {
      one(nm + ".weight", l.w, /*raw=*/false);
    }
    one(nm + ".bias", l.b, /*raw=*/false);
  };
  one(prefix + "norm1.weight", b.n1, /*raw=*/false);
  one(prefix + "norm2.weight", b.n2, /*raw=*/false);
  one(prefix + "attn.q_norm.weight", b.qn, /*raw=*/false);
  one(prefix + "attn.k_norm.weight", b.kn, /*raw=*/false);
  lin(prefix + "attn.qkv_proj", b.qkv);
  lin(prefix + "attn.out_proj", b.out);
  lin(prefix + "mlp.fc1", b.fc1);
  lin(prefix + "mlp.fc2", b.fc2);
  // Pruned, the AdaLN lives in the trunk (_padaln), never in a block.
  if (with_adaln && !_cfg.pruned()) {
    lin(prefix + "adaln_proj.linear", b.adaln);
  }
  if (ok && !convert.empty()) {
    if (!_cvt_stream.valid()) { _cvt_stream = _mc->make_command_stream(); }
    bool enc_ok = true;
    {
      ComputeEncoder e = _cvt_stream.begin_compute();
      for (Linear* l : convert) { enc_ok = encode_fast_(e, *l) && enc_ok; }
    }
    ok = _cvt_stream.commit().wait_ok(nullptr) && enc_ok;
  }
  // Said once, and at debug: a checkpoint that repairs every block is
  // paying for it on every forward, and that is worth being able to see
  // without it turning into a mechanism that silently switched itself
  // off.
  if (repaired > 0 && !_refill_repaired && _mc->session() != nullptr) {
    _refill_repaired = true;
    _mc->session()->log_debug(fmt(
        "MetalMiniMaxH3Transformer: {} tensor(s) of a streamed block are "
        "not raw-readable into a slot and are rebuilt per forward; the "
        "rest still refill", repaired));
  }
  return ok;
}

bool
MetalMiniMaxH3Transformer::load_block_(WeightSet& ws,
                                       const std::string& prefix, Block& b,
                                       bool main, bool with_adaln, Retain r)
{
  // Its blocks, kept or streamed (common/memory-owner.h).
  MemoryUseScope blocks_use(MemoryUse::kBlocks);
  b.n1  = weight_(ws, prefix + "norm1.weight", r);
  b.n2  = weight_(ws, prefix + "norm2.weight", r);
  // A rank of a split DiT: its share of the four projections, cut from
  // the whole ones; norms, the per-head q / k gammas and the AdaLN whole.
  // A main block's share takes the int8 tier's layout; the refiner's
  // keeps its own, as the unsplit model's does.
  if (_cfg.tp.active()) {
    std::string terr;
    // Config::flash: a low-rank pair in place of the weight, already the
    // share's (load_lowrank_ cut it) -- nothing to read.
    auto share = [&](const std::string& nm, TpCut cut) {
      if (const lora::Factors* f = main ? lowrank_of_(nm) : nullptr) {
        Linear l;
        l.lr = f;
        return l;
      }
      return tp_linear_(ws, nm, cut, main, &terr);
    };
    b.qkv = share(prefix + "attn.qkv_proj", TpCut::kQkv);
    if (terr.empty()) { b.out = share(prefix + "attn.out_proj", TpCut::kOut); }
    if (terr.empty()) { b.fc1 = share(prefix + "mlp.fc1", TpCut::kFc1); }
    if (terr.empty()) { b.fc2 = share(prefix + "mlp.fc2", TpCut::kFc2); }
    if (!terr.empty()) {
      if (_mc->session() != nullptr) {
        _mc->session()->error(fmt("MetalMiniMaxH3Transformer: tensor "
                                  "parallel: {}", terr));
      }
      return false;
    }
    // Interleaved for the fused SwiGLU as a kept block's fc1 is -- a
    // STREAMED one at its promotion (keep_rest), paid once, as below.
    if (_fuse_ff && b.fc1.quantized && r == Retain::Cached) {
      interleave_gu_(b.fc1);
    }
    b.qn = weight_(ws, prefix + "attn.q_norm.weight", r);
    b.kn = weight_(ws, prefix + "attn.k_norm.weight", r);
    if (with_adaln && !_cfg.pruned()) {
      b.adaln = linear_(ws, prefix + "adaln_proj.linear", true, r);
      if (b.adaln.empty() || b.adaln.b.empty()) { return false; }
    }
    return !b.n1.empty() && !b.n2.empty() && !b.qn.empty() &&
           !b.kn.empty();
  }
  // A MAIN block's projections in the int8 layout where the tier asks
  // and the weight allows -- baked or not; the refiner (text rows, under
  // the int8 row floor) keeps its own.
  auto proj = [&](const std::string& nm) {
    // Config::flash: a low-rank pair in place of the weight.
    if (const lora::Factors* f = main ? lowrank_of_(nm) : nullptr) {
      Linear l;
      l.lr = f;
      return l;
    }
    Linear l = main ? i8_linear_(ws, nm, r) : Linear{};
    if (l.empty()) { return linear_(ws, nm, false, r); }
    return l;
  };
  b.qkv = proj(prefix + "attn.qkv_proj");
  b.out = proj(prefix + "attn.out_proj");
  b.qn  = weight_(ws, prefix + "attn.q_norm.weight", r);
  b.kn  = weight_(ws, prefix + "attn.k_norm.weight", r);
  // A block that is KEPT is built straight into the interleaved layout.
  // A STREAMED one is not: it is re-read every forward, so the
  // permutation would be paid 50 times a step and cost more than the
  // fusion saves. A streamed block later promoted to resident is
  // interleaved at the promotion, where it is paid once.
  if (main && lowrank_of_(prefix + "mlp.fc1") != nullptr) {
    b.fc1 = proj(prefix + "mlp.fc1");
  } else {
    Linear l = main ? i8_linear_(ws, prefix + "mlp.fc1", r) : Linear{};
    b.fc1 = !l.empty() ? std::move(l)
            : (_fuse_ff && r == Retain::Cached)
                ? fc1_gu_(ws, prefix + "mlp.fc1")
                : linear_(ws, prefix + "mlp.fc1", false, r);
  }
  b.fc2 = proj(prefix + "mlp.fc2");
  // Pruned, the AdaLN lives in the trunk (_padaln), never in a block.
  if (with_adaln && !_cfg.pruned()) {
    b.adaln = linear_(ws, prefix + "adaln_proj.linear", true, r);
    if (b.adaln.empty() || b.adaln.b.empty()) { return false; }
  }
  return !b.n1.empty() && !b.n2.empty() && !b.qkv.empty() && !b.out.empty() &&
         !b.qn.empty() && !b.kn.empty() && !b.fc1.empty() && !b.fc2.empty();
}

// y += B (A x), as two dense GEMMs through an [M, rank] scratch.
//
// Both factors are used in the checkpoint's own orientation -- A is
// [rank, K] and B is [N, rank] -- which is exactly the transposed-weight
// layout `dense_gemm_t_*` wants, so neither needs a transpose. The
// SECOND one accumulates: the base projection has already written y, and
// the delta lands on top of it in place. Encoded after the base GEMM into
// the same stream, so Metal's hazard tracking orders the two.
bool
MetalMiniMaxH3Transformer::lora_gemm_a_(ComputeEncoder& enc,
                                        const SharedBuffer& x,
                                        std::size_t x_off,
                                        const LoraFactors& lf, int M, int K,
                                        float scale, std::size_t lora_off,
                                        const SharedBuffer* t)
{
  const SharedBuffer& ts = t != nullptr ? *t : _s.lora;
  const int r = lf.rank;
  _flops.gemm(M, r, K);
  const bool mma = _use_mma2 && M >= _mma_min_m;
  const metal_compute::ComputeFunction* fa = mma ? lora_route_a_(r) : nullptr;
  // The strength rides HERE on the matrix-core route and on the second
  // GEMM on the steel one, because that is where each has room for it:
  // steel's epilogue is a scalar expression (acc * s + y) while
  // matmul2d's accumulate is a mode with nowhere to put a coefficient, so
  // the mma pair scales its smaller intermediate instead. Same product
  // either way; what must never happen is both, which is why this
  // reports back which one took it.
  enc.set_function(fa != nullptr ? *fa : _fn_gemm);
  enc.set_buffer(0, x, x_off * 2);
  enc.set_buffer(1, lf.a);
  enc.set_buffer(2, lf.a);          // bias slot unused (has_bias = 0)
  enc.set_buffer(3, ts, lora_off * 2);
  enc.set_constant(4, K);
  enc.set_constant(5, r);
  enc.set_constant(6, M);
  enc.set_constant(7, 0);
  if (fa != nullptr) {
    enc.set_constant(8, scale);
    const int BN = (fa == &_fn_lora_a128) ? 128 : 64;
    const unsigned tw = (BN == 128) ? 256u : 128u;
    enc.dispatch({(unsigned)(((r + BN - 1) / BN) * tw),
                  (unsigned)((M + BN - 1) / BN), 1}, {tw, 1, 1});
    return true;
  }
  enc.dispatch({(unsigned)(((r + 31) / 32) * 32),
                (unsigned)(((M + 63) / 64) * 2), 2}, {32, 2, 2});
  return false;
}

void
MetalMiniMaxH3Transformer::lora_gemm_b_(ComputeEncoder& enc,
                                        const LoraFactors& lf,
                                        const SharedBuffer& y,
                                        std::size_t y_off, int M, int N,
                                        bool scale_applied, float scale,
                                        std::size_t lora_off,
                                        const SharedBuffer* t)
{
  const SharedBuffer& ts = t != nullptr ? *t : _s.lora;
  // The second GEMM contracts over the PER-PART rank of a banded pair,
  // reading its window of the [M, lf.rank] t -- see Factors::banded.
  const bool band = lf.banded();
  const int r = lf.b_rank();
  _flops.gemm(M, N, r);   // a banded B reads its group's share of rank
  const bool mma = _use_mma2 && M >= _mma_min_m;
  // The accumulating tiles have no scale of their own, so this route is
  // legal only once the FIRST GEMM applied the strength.
  const metal_compute::ComputeFunction* fb =
      (mma && scale_applied) ? lora_route_b_(r, N) : nullptr;
  if (band && fb != nullptr) {
    // The banded twin of the tile the rank chose, unless its width would
    // straddle a part's group -- the 256-wide tile over q/k/v grouped per
    // 128-wide head -- in which case the 128-wide one serves it.
    const bool wide = fb == &_fn_lora_b256 && lf.group % 256 == 0;
    fb = wide ? &_fn_lora_b256_band : &_fn_lora_b128_band;
    if (!fb->valid() || lf.group % 128 != 0) { fb = nullptr; }
  }
  if (band && fb == nullptr) {
    // Steel, banded: BN 32 divides every group this model has.
    enc.set_function(_fn_gemm_acc_band);
    enc.set_buffer(0, ts, lora_off * 2);
    enc.set_buffer(1, lf.b);
    enc.set_buffer(2, lf.b);
    enc.set_buffer(3, y, y_off * 2);
    enc.set_constant(4, r);
    enc.set_constant(5, N);
    enc.set_constant(6, M);
    enc.set_constant(7, 0);
    enc.set_constant(8, scale_applied ? 1.0f : scale);
    enc.set_constant(9, lf.rank);
    enc.set_constant(10, lf.group);
    enc.set_constant(11, lf.parts);
    enc.dispatch({(unsigned)(((N + 31) / 32) * 32),
                  (unsigned)(((M + 63) / 64) * 2), 2}, {32, 2, 2});
    return;
  }
  enc.set_function(fb != nullptr ? *fb : _fn_gemm_acc);
  enc.set_buffer(0, ts, lora_off * 2);
  enc.set_buffer(1, lf.b);
  enc.set_buffer(2, lf.b);
  enc.set_buffer(3, y, y_off * 2);
  enc.set_constant(4, r);
  enc.set_constant(5, N);
  enc.set_constant(6, M);
  enc.set_constant(7, 0);
  enc.set_constant(8, scale_applied ? 1.0f : scale);
  if (band) {                         // a banded mma twin, see above
    enc.set_constant(9, lf.rank);
    enc.set_constant(10, lf.group);
    enc.set_constant(11, lf.parts);
  }
  if (fb != nullptr) {
    const int BN =
        (fb == &_fn_lora_b256 || fb == &_fn_lora_b256_band) ? 256 : 128;
    enc.dispatch({(unsigned)(((N + BN - 1) / BN) * 256),
                  (unsigned)((M + 127) / 128), 1}, {256, 1, 1});
    return;
  }
  enc.dispatch({(unsigned)(((N + 31) / 32) * 32),
                (unsigned)(((M + 63) / 64) * 2), 2}, {32, 2, 2});
}

void
MetalMiniMaxH3Transformer::lora_apply_(ComputeEncoder& enc,
                                       const SharedBuffer& x,
                                       std::size_t x_off,
                                       const LoraStack& st,
                                       const SharedBuffer& y,
                                       std::size_t y_off, int M, int N, int K)
{
  if (st.empty() || _s.lora.empty() || !_fn_gemm_acc.valid()) { return; }
  // Strength 0 is dropped in lora_stack_, so a slot that reaches here
  // has something to add. Each one runs its own pair into its own
  // scratch region and accumulates onto the same y; the order they land
  // in does not matter because addition is what they do.
  for (int i = 0; i < st.n; ++i) {
    const LoraStack::Use& u = st.s[i];
    const bool scaled =
        lora_gemm_a_(enc, x, x_off, *u.f, M, K, u.scale, u.base);
    lora_gemm_b_(enc, *u.f, y, y_off, M, N, scaled, u.scale, u.base);
  }
}

void
MetalMiniMaxH3Transformer::lora_apply_rows_(ComputeEncoder& enc,
                                            const SharedBuffer& x,
                                            std::size_t x_off,
                                            const LoraStack& st,
                                            const SharedBuffer& y,
                                            std::size_t y_off, int M, int N,
                                            int K)
{
  if (st.empty() || M <= 0) { return; }
  const int piece =
      _lora_scratch_rows > 0
          ? (int)std::min<std::size_t>(_lora_scratch_rows, (std::size_t)M)
          : M;
  // Each piece reuses the slot's [rows, rank] region (a piece is at most
  // _lora_scratch_rows, a use's rank at most the slot's max_rank): the
  // encoder is SERIAL (DispatchTypeSerial, ComputeEncoder's default), so
  // a piece's x A^T runs after the one before read it. Not to be called
  // inside a concurrent_scope.
  for (int m0 = 0; m0 < M; m0 += piece) {
    const int m = std::min(piece, M - m0);
    lora_apply_(enc, x, x_off + (std::size_t)m0 * (std::size_t)K, st, y,
                y_off + (std::size_t)m0 * (std::size_t)N, m, N, K);
  }
}

// PI-H3 ON FLASH (Config::curve_from): the stock pruned DiT checked --
// its [knots, 8] curve table, the release's 50 blocks' AdaLN -- and the
// config made the pruned form's (curve_grid, the AdaLN's 8 inputs).
// Idempotent; true with nothing done for any other config.
bool
MetalMiniMaxH3Transformer::on_stock_curve(Config& cfg, std::string* err)
{
  if (!cfg.flash || cfg.curve_from.empty()) { return true; }
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = m; }
    return false;
  };
  const auto w = MetalLlamaWeights::open_model(cfg.curve_from);
  const auto* ti = w.has_value() ? w->info("adaln_t_table") : nullptr;
  if (ti == nullptr || ti->shape.size() != 2 || ti->shape[1] != 8 ||
      ti->shape[0] < 2) {
    return fail("'" + cfg.curve_from + "' is not the stock pruned DiT (no "
                "[knots, 8] adaln_t_table)");
  }
  // The release's blocks, as the stock DiT holds one AdaLN a block (the
  // released H3's 50): Flash's kept and dropped add up to them.
  int rel = 0;
  while (w->has("blocks." + std::to_string(rel) +
                ".adaln_proj.linear.weight")) {
    ++rel;
  }
  if (rel == 0 || !w->has("final_layer.adaln_proj.linear.weight") ||
      cfg.n_layers + (int)cfg.dropped_blocks.size() != rel) {
    return fail(fmt("its {} blocks and {} left out do not add up to the "
                    "stock DiT's {}", cfg.n_layers,
                    cfg.dropped_blocks.size(), rel)());
  }
  cfg.curve_grid = (int)ti->shape[0];
  cfg.time_dim = 8;
  return true;
}

// The resident low-rank pair a main block's projection `nm` (its
// `blocks.<L>.` name, e.g. `blocks.4.mlp.fc1`) is, or null: none held
// (no Flash, or a weight of its own there).
const lora::Factors*
MetalMiniMaxH3Transformer::lowrank_of_(const std::string& nm) const
{
  if (_lowrank.empty() || nm.compare(0, 7, "blocks.") != 0) {
    return nullptr;
  }
  const std::size_t dot = nm.find('.', 7);
  if (dot == std::string::npos) { return nullptr; }
  int L = -1;
  try {
    L = std::stoi(nm.substr(7, dot - 7));
  } catch (...) {
    return nullptr;
  }
  if (L < 0 || (std::size_t)L >= _lowrank.size()) { return nullptr; }
  const LowRank& lr = _lowrank[(std::size_t)L];
  const std::string rest = nm.substr(dot + 1);
  const lora::Factors* f = rest == "attn.qkv_proj"   ? &lr.qkv
                           : rest == "attn.out_proj" ? &lr.out
                           : rest == "mlp.fc1"       ? &lr.fc1
                           : rest == "mlp.fc2"       ? &lr.fc2
                                                     : nullptr;
  return f != nullptr && !f->empty() ? f : nullptr;
}

// HYPERFLOW H3 FLASH's low-rank projections (Config::flash), read once
// and held resident: `<proj>.down.weight` [rank, in] is A and
// `.up.weight` [out, rank] is B, in the checkpoint's orientation as an
// adapter's factors are, so the adapter GEMMs run them. q|k|v is
// BANDED: q's, k's and v's downs stacked at one part rank (each
// zero-padded to the widest), their ups side by side -- the qkv output
// flat, as this file's fused int8 q|k|v is, each third contracting over
// its own part. A projection that has no pair keeps its own weight.
bool
MetalMiniMaxH3Transformer::load_lowrank_(WeightSet& ws, std::string* err)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = m; }
    return false;
  };
  const Config& c = _cfg;
  // The checkpoint's widths: a RANK's config is its share's (rank_config),
  // and its pairs are read whole, then cut to the share below.
  const int H = c.hidden, I = full_inner_(), F = full_ffn_();
  const bool rank = c.tp.active();
  if (c.qkv_per_head) {
    return fail("its low-rank q|k|v is read flat, and this config groups "
                "q|k|v per head");
  }
  if (!_fn_gemm_acc_band.valid() || !_fn_fill_zero.valid()) {
    return fail("this build has no banded accumulating GEMM or zero fill "
                "for its low-rank projections");
  }
  MemoryUseScope weights_use(MemoryUse::kBlocks);
  // [r, K] and [N, r] bf16, or "" with nothing read.
  struct Pair { SharedBuffer a, b; int r = 0; };
  auto info2 = [&](const std::string& nm, int rows, int cols, int* r,
                   bool down) {
    const auto* ti = ws.src().info(nm);
    if (ti == nullptr) { return false; }
    if (ti->dtype != "BF16" || ti->shape.size() != 2) { return false; }
    const int a0 = (int)ti->shape[0], a1 = (int)ti->shape[1];
    if (down) {
      *r = a0;
      return a1 == cols && a0 > 0;
    }
    return a0 == rows && a1 == *r;
  };
  std::string why;
  auto pair = [&](const std::string& pre, int N, int K, Pair& out,
                  bool keep) -> int {    // 1 read, 0 absent, -1 failed
    const std::string dn = pre + ".down.weight", up = pre + ".up.weight";
    const bool hd = ws.src().has(dn), hu = ws.src().has(up);
    if (!hd && !hu) { return 0; }
    int r = 0;
    if (!hd || !hu || !info2(dn, 0, K, &r, true) ||
        !info2(up, N, 0, &r, false)) {
      why = pre + ": its low-rank pair is not bf16 [rank, " +
            std::to_string(K) + "] and [" + std::to_string(N) + ", rank]";
      return -1;
    }
    out.r = r;
    // Kept as the model's own (cached) where used as stored; read and
    // let go where it is copied into a banded pair.
    if (keep) {
      out.a = weight_(ws, dn, Retain::Cached);
      out.b = weight_(ws, up, Retain::Cached);
    } else {
      out.a = ws.read(dn, _mc, WeightSet::Residency::Copied);
      out.b = ws.read(up, _mc, WeightSet::Residency::Copied);
    }
    if (out.a.empty() || out.b.empty()) {
      why = pre + ": its low-rank pair cannot be read";
      return -1;
    }
    return 1;
  };
  auto plain = [&](const std::string& pre, int N, int K,
                   lora::Factors& f) {
    Pair p;
    // A rank's are read and let go (its cut is its own buffer): the set
    // keeps none of the whole pair.
    const int got = pair(pre, N, K, p, /*keep=*/!rank);
    if (got <= 0) { return got == 0; }
    f.a = std::move(p.a);
    f.b = std::move(p.b);
    f.rank = p.r;
    _lr_rank_max = std::max(_lr_rank_max, p.r);
    return true;
  };
  _lowrank.clear();
  _lowrank.resize((std::size_t)c.n_layers);
  _lr_banded_bytes = 0;
  std::size_t held = 0;
  int pairs = 0;
  for (int L = 0; L < c.n_layers; ++L) {
    LowRank& lr = _lowrank[(std::size_t)L];
    const std::string b = "blocks." + std::to_string(L) + ".";
    if (!plain(b + "attn.out_proj", H, I, lr.out) ||
        !plain(b + "mlp.fc1", 2 * F, H, lr.fc1) ||
        !plain(b + "mlp.fc2", H, F, lr.fc2)) {
      return fail(why);
    }
    Pair q[3];
    const char* part[3] = {"attn.q_proj", "attn.k_proj", "attn.v_proj"};
    int n = 0;
    for (int i = 0; i < 3; ++i) {
      const int got = pair(b + part[i], I, H, q[i], /*keep=*/false);
      if (got < 0) { return fail(why); }
      n += got;
    }
    if (n != 0 && n != 3) {
      return fail(b + "attn: some of q / k / v are low-rank and some not");
    }
    if (n == 3) {
      if (ws.src().has(b + "attn.qkv_proj.weight")) {
        return fail(b + "attn: both a q|k|v weight and low-rank q / k / v");
      }
      int pr = 0;
      for (const Pair& x : q) { pr = std::max(pr, x.r); }
      const std::size_t a_el = (std::size_t)3 * pr * H;
      const std::size_t b_el = (std::size_t)3 * I * pr;
      SharedBuffer A = _mc->make_shared_buffer(a_el * 2);
      SharedBuffer B = _mc->make_shared_buffer(b_el * 2);
      if (A.empty() || B.empty()) {
        return fail(b + "attn: no memory for its banded q|k|v pair");
      }
      auto* ad = static_cast<std::uint16_t*>(A.contents());
      auto* bd = static_cast<std::uint16_t*>(B.contents());
      std::memset(ad, 0, a_el * 2);
      std::memset(bd, 0, b_el * 2);
      for (int i = 0; i < 3; ++i) {
        const auto* da = static_cast<const std::uint16_t*>(q[i].a.contents());
        const auto* ub = static_cast<const std::uint16_t*>(q[i].b.contents());
        // A: part i's rows [i * pr, i * pr + r), the rest zero.
        std::memcpy(ad + (std::size_t)i * pr * H, da,
                    (std::size_t)q[i].r * H * 2);
        // B: output rows [i * I, (i + 1) * I), each pr wide, its first r
        // the part's and the rest zero.
        for (int row = 0; row < I; ++row) {
          std::memcpy(bd + ((std::size_t)i * I + row) * pr,
                      ub + (std::size_t)row * q[i].r,
                      (std::size_t)q[i].r * 2);
        }
      }
      _lr_banded_bytes += A.byte_size() + B.byte_size();
      lr.qkv.a = std::move(A);
      lr.qkv.b = std::move(B);
      lr.qkv.rank = 3 * pr;
      lr.qkv.parts = 3;
      lr.qkv.group = I;
      _lr_rank_max = std::max(_lr_rank_max, 3 * pr);
    }
    // A RANK's share of each pair (tp_cut_factors_), as an adapter's is
    // cut: q|k|v's and fc1's up rows of its heads and feed-forward rows,
    // their downs whole; the out projection's and fc2's down columns, their
    // ups whole -- each of the two then a partial sum, completed by the
    // exchange the dense share's is. Every pair of a rank its own buffers.
    if (rank) {
      const std::string w = "HyperFlow H3 Flash block " + std::to_string(L);
      std::string cerr;
      if (!tp_cut_factors_(lr.qkv, TpCut::kQkv, w + " q|k|v", &cerr) ||
          !tp_cut_factors_(lr.out, TpCut::kOut, w + " out", &cerr) ||
          !tp_cut_factors_(lr.fc1, TpCut::kFc1, w + " fc1", &cerr) ||
          !tp_cut_factors_(lr.fc2, TpCut::kFc2, w + " fc2", &cerr)) {
        return fail(cerr);
      }
    }
    for (const lora::Factors* f : {&lr.qkv, &lr.out, &lr.fc1, &lr.fc2}) {
      if (!f->empty()) {
        held += f->a.byte_size() + f->b.byte_size();
        ++pairs;
      }
    }
  }
  // A rank's pairs are all its own buffers, not the set's entries: held
  // beside it (held_bytes), as the unsplit model's banded q|k|v are.
  if (rank) { _lr_banded_bytes = held; }
  if (_lr_rank_max > kFlashRankBound) {
    return fail(fmt("a low-rank pair of rank {} is wider than the {} the "
                    "scratch estimate books", _lr_rank_max,
                    kFlashRankBound)());
  }
  if (_mc->session() != nullptr) {
    _mc->session()->info(fmt(
        "MetalMiniMaxH3Transformer: HyperFlow H3 Flash: {} blocks ({} of "
        "the release's left out), {} low-rank projections held resident "
        "({:.2f} GB, widest rank {})", c.n_layers, c.dropped_blocks.size(),
        pairs, (double)held / 1e9, _lr_rank_max));
  }
  return true;
}

// y = B (A x) for a low-rank projection, then the adapters on top. The
// pair is an adapter's with no base under it: its first GEMM into _s.lr,
// its second accumulating -- so y is zeroed first (the banded q|k|v has
// no writing form) -- at strength 1.
void
MetalMiniMaxH3Transformer::lowrank_gemm_(ComputeEncoder& enc,
                                         const SharedBuffer& x,
                                         std::size_t x_off,
                                         const lora::Factors& f,
                                         const SharedBuffer& y,
                                         std::size_t y_off, int M, int N,
                                         int K, const LoraStack* lora)
{
  if (M <= 0) { return; }
  // No scratch for the pair's x A^T: the forward would leave y as it
  // was. Latched, and the forward fails on it.
  if (_s.lr.empty()) { _lr_failed = true; return; }
  // In row bands as gemm_ bands -- narrow enough for the matrix-core
  // tiles' 32-bit addressing (mma_row_band), a whole-layout forward's
  // fc1 [M, 28672] past 2 GB at M > 37,449 -- and never past the pair's
  // scratch (_lora_scratch_rows, which _s.lr shares). Each band zeroed
  // just before its accumulating second GEMM (the banded q|k|v has no
  // writing form), then the adapters on the same band, as gemm_ runs
  // them: their scratch offset by the band's rows.
  const int band = std::max(
      1, std::min((int)_lora_scratch_rows, mma_row_band(N, K)));
  const int nl = lora != nullptr ? lora->n : 0;
  for (int m0 = 0; m0 < M; m0 += band) {
    const int rows = std::min(band, M - m0);
    const std::size_t xo = x_off + (std::size_t)m0 * K;
    const std::size_t yo = y_off + (std::size_t)m0 * N;
    const std::uint32_t n = (std::uint32_t)((std::size_t)rows * N);
    enc.set_function(_fn_fill_zero);
    enc.set_buffer(0, y, yo * 2);
    enc.set_constant(1, n);
    enc.dispatch({(unsigned)n, 1, 1}, {256, 1, 1});
    lora_gemm_a_(enc, x, xo, f, rows, K, 1.0f, 0, &_s.lr);
    lora_gemm_b_(enc, f, y, yo, rows, N, /*scale_applied=*/true, 1.0f, 0,
                 &_s.lr);
    for (int i = 0; i < nl; ++i) {
      const LoraStack::Use& u = lora->s[i];
      const std::size_t lo = u.base + (std::size_t)m0 * u.f->rank;
      const bool scaled =
          lora_gemm_a_(enc, x, xo, *u.f, rows, K, u.scale, lo);
      lora_gemm_b_(enc, *u.f, y, yo, rows, N, scaled, u.scale, lo);
    }
  }
}

// The live adapters for one projection, in slot order.
//
// An adapter that cannot or should not run is dropped HERE, so nothing
// downstream has to re-check it: a slot the file did not touch, a
// strength of zero (a legitimate request -- an A/B against the
// un-adapted model -- and the cheapest way to serve it is to encode
// nothing, which also makes "off" exactly off rather than a pair of
// roundings that cancel), or a build with no accumulating GEMM.
MetalMiniMaxH3Transformer::LoraStack
MetalMiniMaxH3Transformer::lora_stack_(bool refiner, int layer,
                                       LoraFactors BlockLora::* which) const
{
  LoraStack st;
  if (_s.lora.empty() || !_fn_gemm_acc.valid()) { return st; }
  for (std::size_t si = 0; si < _lora.size(); ++si) {
    const LoraSlot& sl = _lora[si];
    const std::vector<BlockLora>& v = refiner ? sl.refiner : sl.blocks;
    if (layer < 0 || (std::size_t)layer >= v.size()) { continue; }
    const LoraFactors* f = &(v[(std::size_t)layer].*which);
    // Spilled (shape only): the streamed copy read in for this block.
    if (f->empty() && f->rank > 0 && !refiner &&
        layer == _lora_stream_layer && si < _lora_stream.size()) {
      f = &(_lora_stream[si].*which);
    }
    st.add(*f, sl.scale, _lora_scratch_rows * (std::size_t)sl.rank_prefix);
  }
  return st;
}

bool
MetalMiniMaxH3Transformer::lora_resident_(
    int layer, LoraFactors BlockLora::* which) const
{
  for (const LoraSlot& sl : _lora) {
    if (layer < 0 || (std::size_t)layer >= sl.blocks.size()) { continue; }
    const LoraFactors& f = sl.blocks[(std::size_t)layer].*which;
    if (f.empty() && f.rank > 0) { return false; }
  }
  return true;
}

// ---- adapter factors streamed with their block (see the header) ------

MetalMiniMaxH3Transformer::SpillFile::~SpillFile()
{
  if (fd >= 0) { ::close(fd); }
}

namespace {

bool
pwrite_all(int fd, const void* p, std::size_t n, std::uint64_t off)
{
  const auto* c = static_cast<const char*>(p);
  while (n > 0) {
    const ssize_t w = ::pwrite(fd, c, n, (off_t)off);
    if (w <= 0) { return false; }
    c += w;
    n -= (std::size_t)w;
    off += (std::uint64_t)w;
  }
  return true;
}

bool
pread_all(int fd, void* p, std::size_t n, std::uint64_t off)
{
  auto* c = static_cast<char*>(p);
  while (n > 0) {
    const ssize_t r = ::pread(fd, c, n, (off_t)off);
    if (r <= 0) { return false; }
    c += r;
    n -= (std::size_t)r;
    off += (std::uint64_t)r;
  }
  return true;
}

}  // namespace

bool
MetalMiniMaxH3Transformer::spill_lora_()
{
  if (_lora.empty() || std::getenv("VPIPE_H3_LORA_RESIDENT") != nullptr) {
    return false;
  }
  const std::string tmpl =
      (temp_root() / "vpipe-h3-lora-XXXXXX").string();
  std::vector<char> name(tmpl.begin(), tmpl.end());
  name.push_back('\0');
  const int fd = ::mkstemp(name.data());
  if (fd < 0) { return false; }
  ::unlink(name.data());   // gone with the descriptor, crash or not

  std::vector<std::vector<BlockSpill>> at(_lora.size());
  std::vector<BlockLora> stream(_lora.size());
  std::uint64_t off = 0;
  std::size_t spilled = 0;
  // Into the file first, every slot and block; only then is anything
  // freed, so a failed write leaves the model exactly as bound.
  for (std::size_t si = 0; si < _lora.size(); ++si) {
    LoraSlot& sl = _lora[si];
    at[si].resize(sl.blocks.size());
    for (std::size_t L = 0; L < sl.blocks.size(); ++L) {
      // A block resident now (pinned at load) keeps its factors.
      if (L < _blocks.size() && !_blocks[L].qkv.empty()) { continue; }
      for (std::size_t m = 0; m < std::size(kLoraMembers); ++m) {
        const LoraFactors& f = sl.blocks[L].*kLoraMembers[m];
        if (f.empty()) { continue; }
        LoraSpillAt& w = at[si][L].*kSpillMembers[m];
        w.a_off = off;
        w.a_bytes = f.a.byte_size();
        w.b_off = off + w.a_bytes;
        w.b_bytes = f.b.byte_size();
        if (!pwrite_all(fd, f.a.contents(), w.a_bytes, w.a_off) ||
            !pwrite_all(fd, f.b.contents(), w.b_bytes, w.b_off)) {
          ::close(fd);
          return false;
        }
        off += w.a_bytes + w.b_bytes;
        // The streamed set: one buffer pair per projection, the size of
        // the largest block's.
        LoraFactors& d = stream[si].*kLoraMembers[m];
        if (d.a.byte_size() < w.a_bytes) {
          d.a = _mc->make_shared_buffer(w.a_bytes);
        }
        if (d.b.byte_size() < w.b_bytes) {
          d.b = _mc->make_shared_buffer(w.b_bytes);
        }
        if (d.a.empty() || d.b.empty()) {
          ::close(fd);
          return false;
        }
        ++spilled;
      }
    }
  }
  if (spilled == 0) {
    ::close(fd);
    return false;
  }
  for (std::size_t si = 0; si < _lora.size(); ++si) {
    for (std::size_t L = 0; L < _lora[si].blocks.size(); ++L) {
      for (std::size_t m = 0; m < std::size(kLoraMembers); ++m) {
        if ((at[si][L].*kSpillMembers[m]).a_bytes == 0) { continue; }
        LoraFactors& f = _lora[si].blocks[L].*kLoraMembers[m];
        f.a = metal_compute::SharedBuffer{};   // the shape stays
        f.b = metal_compute::SharedBuffer{};
      }
    }
  }
  std::size_t held = 0;
  for (const BlockLora& b : stream) {
    for (auto m : kLoraMembers) {
      held += (b.*m).a.byte_size() + (b.*m).b.byte_size();
    }
  }
  _lora_spill_file.fd = fd;
  _lora_spill = std::move(at);
  _lora_stream = std::move(stream);
  _lora_stream_layer = -1;
  if (_mc->session() != nullptr) {
    _mc->session()->info(fmt(
        "MetalMiniMaxH3Transformer: adapter factors stream with their "
        "blocks -- {} MB spilled ({} projections), {} MB held for the "
        "streamed block", off >> 20, spilled, held >> 20));
  }
  return true;
}

bool
MetalMiniMaxH3Transformer::fill_lora_(int layer)
{
  if (_lora_spill_file.fd < 0 || layer == _lora_stream_layer) {
    return true;
  }
  for (std::size_t si = 0; si < _lora.size(); ++si) {
    if ((std::size_t)layer >= _lora_spill[si].size()) { continue; }
    const BlockLora& shape = _lora[si].blocks[(std::size_t)layer];
    for (std::size_t m = 0; m < std::size(kLoraMembers); ++m) {
      const LoraSpillAt& w =
          _lora_spill[si][(std::size_t)layer].*kSpillMembers[m];
      if (w.a_bytes == 0) { continue; }
      LoraFactors& d = _lora_stream[si].*kLoraMembers[m];
      const LoraFactors& f = shape.*kLoraMembers[m];
      // Given back with the slot pair once every block was kept
      // (release_idle_slots); made again for a block streamed since.
      if (d.a.byte_size() < w.a_bytes) {
        d.a = _mc->make_shared_buffer(w.a_bytes);
      }
      if (d.b.byte_size() < w.b_bytes) {
        d.b = _mc->make_shared_buffer(w.b_bytes);
      }
      if (d.a.empty() || d.b.empty() ||
          !pread_all(_lora_spill_file.fd, d.a.contents(), w.a_bytes,
                     w.a_off) ||
          !pread_all(_lora_spill_file.fd, d.b.contents(), w.b_bytes,
                     w.b_off)) {
        if (_mc->session() != nullptr) {
          _mc->session()->error(fmt(
              "MetalMiniMaxH3Transformer: adapter factors of block {} "
              "could not be read back", layer));
        }
        _lora_stream_layer = -1;
        return false;
      }
      d.rank = f.rank;
      d.parts = f.parts;
      d.group = f.group;
    }
  }
  _lora_stream_layer = layer;
  return true;
}

void
MetalMiniMaxH3Transformer::keep_lora_(int layer)
{
  if (_lora_spill_file.fd < 0 || layer != _lora_stream_layer) { return; }
  for (std::size_t si = 0; si < _lora.size(); ++si) {
    if ((std::size_t)layer >= _lora_spill[si].size()) { continue; }
    for (std::size_t m = 0; m < std::size(kLoraMembers); ++m) {
      const LoraSpillAt& w =
          _lora_spill[si][(std::size_t)layer].*kSpillMembers[m];
      if (w.a_bytes == 0) { continue; }
      LoraFactors& f =
          _lora[si].blocks[(std::size_t)layer].*kLoraMembers[m];
      const LoraFactors& src = _lora_stream[si].*kLoraMembers[m];
      metal_compute::SharedBuffer a = _mc->make_shared_buffer(w.a_bytes);
      metal_compute::SharedBuffer b = _mc->make_shared_buffer(w.b_bytes);
      if (a.empty() || b.empty()) { continue; }   // stays streamed
      std::memcpy(a.contents(), src.a.contents(), w.a_bytes);
      std::memcpy(b.contents(), src.b.contents(), w.b_bytes);
      f.a = std::move(a);
      f.b = std::move(b);
    }
  }
}

std::size_t
MetalMiniMaxH3Transformer::lora_layer_bytes_(int layer) const
{
  if (_lora_spill_file.fd < 0) { return 0; }
  std::size_t n = 0;
  for (const auto& per_block : _lora_spill) {
    if ((std::size_t)layer >= per_block.size()) { continue; }
    for (auto m : kSpillMembers) {
      const LoraSpillAt& w = per_block[(std::size_t)layer].*m;
      n += (std::size_t)(w.a_bytes + w.b_bytes);
    }
  }
  return n;
}

std::size_t
MetalMiniMaxH3Transformer::wire_lora_(int layer, bool on)
{
  if (_lora_spill_file.fd < 0) { return 0; }
  std::size_t changed = 0;
  for (std::size_t si = 0; si < _lora.size(); ++si) {
    if ((std::size_t)layer >= _lora_spill[si].size()) { continue; }
    for (std::size_t m = 0; m < std::size(kLoraMembers); ++m) {
      if ((_lora_spill[si][(std::size_t)layer].*kSpillMembers[m])
              .a_bytes == 0) {
        continue;
      }
      LoraFactors& f =
          _lora[si].blocks[(std::size_t)layer].*kLoraMembers[m];
      changed += _wire.wire_one(_mc, f.a, on);
      changed += _wire.wire_one(_mc, f.b, on);
    }
  }
  return changed;
}

void
MetalMiniMaxH3Transformer::drop_lora_(int layer)
{
  if (_lora_spill_file.fd < 0) { return; }
  for (std::size_t si = 0; si < _lora.size(); ++si) {
    if ((std::size_t)layer >= _lora_spill[si].size()) { continue; }
    for (std::size_t m = 0; m < std::size(kLoraMembers); ++m) {
      if ((_lora_spill[si][(std::size_t)layer].*kSpillMembers[m])
              .a_bytes == 0) {
        continue;
      }
      LoraFactors& f =
          _lora[si].blocks[(std::size_t)layer].*kLoraMembers[m];
      f.a = metal_compute::SharedBuffer{};
      f.b = metal_compute::SharedBuffer{};
    }
  }
  if (layer == _lora_stream_layer) { _lora_stream_layer = -1; }
}

MetalMiniMaxH3Transformer::LoraStack
MetalMiniMaxH3Transformer::lora_stack_final_() const
{
  LoraStack st;
  if (_s.lora.empty() || !_fn_gemm_acc.valid()) { return st; }
  for (const LoraSlot& sl : _lora) {
    st.add(sl.final_adaln, sl.scale,
           _lora_scratch_rows * (std::size_t)sl.rank_prefix);
  }
  return st;
}

const MetalMiniMaxH3Transformer::Block&
MetalMiniMaxH3Transformer::set_block_(int L, const Block& b,
                                      Block& tmp) const
{
  // Buffers are not copyable: the substitute block holds refcount-
  // sharing aliases of the block's (and the overwrites') allocations,
  // released when it goes, after the block's commit has retained them.
  auto al = [](const SharedBuffer& s) {
    return s.empty() ? SharedBuffer{} : s.subview(0, s.byte_size());
  };
  // EVERY field of a Linear: one added there must be added here, or a
  // substitute block runs without it (the size pins the list).
  static_assert(sizeof(Linear) == 2072,
                "a field added to Linear must be aliased in set_block_");
  auto lin = [&](const Linear& s, Linear& d) {
    d.w = al(s.w); d.b = al(s.b);
    d.codes = al(s.codes); d.scales = al(s.scales); d.qbias = al(s.qbias);
    d.quantized = s.quantized; d.bits = s.bits; d.gu_inter = s.gu_inter;
    d.f8 = s.f8; d.f8_scale = al(s.f8_scale); d.f8_per_row = s.f8_per_row;
    d.f8_rot = s.f8_rot; d.f8_srel = al(s.f8_srel); d.f8_cb = al(s.f8_cb);
    d.f8_qgroup = s.f8_qgroup; d.f8_nhi = s.f8_nhi; d.f8_swz = s.f8_swz;
    d.f8_pq = al(s.f8_pq); d.gc = s.gc; d.n = s.n; d.k = s.k;
    d.cscales = al(s.cscales); d.i8x = s.i8x; d.cr = s.cr;
    d.cr_w4 = s.cr_w4; d.pc = s.pc; d.ds = s.ds; d.ps = s.ps;
    d.lr = s.lr;
  };
  bool any = false;
  for (const LoraSlot& sl : _lora) {
    if (sl.scale == 0.0f || (std::size_t)L >= sl.set_blocks.size()) {
      continue;
    }
    const LoraSlot::SetBlock& sb = sl.set_blocks[(std::size_t)L];
    if (sb.out.empty() && sb.fc1.empty() && sb.fc2.empty()) {
      continue;
    }
    if (!any) {
      any = true;
      tmp.n1 = al(b.n1); tmp.n2 = al(b.n2);
      tmp.qn = al(b.qn); tmp.kn = al(b.kn);
      lin(b.qkv, tmp.qkv); lin(b.out, tmp.out); lin(b.fc1, tmp.fc1);
      lin(b.fc2, tmp.fc2); lin(b.adaln, tmp.adaln);
    }
    if (!sb.out.empty()) { tmp.out = Linear{}; lin(sb.out, tmp.out); }
    if (!sb.fc1.empty()) { tmp.fc1 = Linear{}; lin(sb.fc1, tmp.fc1); }
    if (!sb.fc2.empty()) { tmp.fc2 = Linear{}; lin(sb.fc2, tmp.fc2); }
  }
  return any ? tmp : b;
}

const SharedBuffer&
MetalMiniMaxH3Transformer::set_final_norm_() const
{
  for (const LoraSlot& sl : _lora) {
    if (sl.scale != 0.0f && !sl.set_final_norm.empty()) {
      return sl.set_final_norm;
    }
  }
  return _final_norm;
}

const MetalMiniMaxH3Transformer::Linear&
MetalMiniMaxH3Transformer::set_video_out_() const
{
  for (const LoraSlot& sl : _lora) {
    if (sl.scale != 0.0f && !sl.set_video_out.w.empty()) {
      return sl.set_video_out;
    }
  }
  return _video_out;
}

const MetalMiniMaxH3Transformer::Linear&
MetalMiniMaxH3Transformer::set_audio_out_() const
{
  for (const LoraSlot& sl : _lora) {
    if (sl.scale != 0.0f && !sl.set_audio_out.w.empty()) {
      return sl.set_audio_out;
    }
  }
  return _audio_out;
}

bool
MetalMiniMaxH3Transformer::lora_overwrites() const
{
  for (const LoraSlot& sl : _lora) {
    if (sl.sets > 0 || sl.dwd) { return true; }
  }
  return false;
}

int
MetalMiniMaxH3Transformer::dwd_slot() const
{
  for (std::size_t i = 0; i < _lora.size(); ++i) {
    if (_lora[i].dwd && _lora[i].scale != 0.0f) { return (int)i; }
  }
  return -1;
}

std::string
MetalMiniMaxH3Transformer::dwd_file() const
{
  const int i = dwd_slot();
  return i < 0 ? std::string() : _lora[(std::size_t)i].path;
}

int
MetalMiniMaxH3Transformer::lora_modules() const
{
  int n = 0;
  for (const LoraSlot& sl : _lora) { n += sl.modules; }
  return n;
}

int
MetalMiniMaxH3Transformer::lora_banded(int slot) const
{
  return (slot >= 0 && (std::size_t)slot < _lora.size())
      ? _lora[(std::size_t)slot].banded : 0;
}

std::vector<std::uint16_t>
MetalMiniMaxH3Transformer::widened_for_test(int block, int which, int* n,
                                           int* k)
{
  std::vector<std::uint16_t> out;
  if (!_ws || which < 0 || which > 3) { return out; }
  Block b;
  if (!load_block_(*_ws, blk_("blocks.", block, ""), b, /*main=*/true,
                   /*with_adaln=*/false, Retain::Streamed)) {
    return out;
  }
  const Linear& l = which == 0 ? b.qkv
                    : which == 1 ? b.out : which == 2 ? b.fc1 : b.fc2;
  const int N = l.n, K = l.k;
  if (N <= 0 || K <= 0) { return out; }
  SharedBuffer dense;
  if (l.gc > 0) {
    if (!_cvt_stream.valid()) { _cvt_stream = _mc->make_command_stream(); }
    Linear iv;
    const Linear* d = nullptr;
    {
      ComputeEncoder e = _cvt_stream.begin_compute();
      d = i8_dense_(e, l, l.codes, l.cscales, iv, N, K);
    }
    if (d == nullptr || !_cvt_stream.commit().wait_ok(nullptr)) {
      return out;
    }
    dense = std::move(iv.w);
  } else if (!l.quantized && !l.w.empty()) {
    dense = l.w.subview(0, l.w.byte_size());
  } else {
    return out;
  }
  const std::size_t cnt = (std::size_t)N * (std::size_t)K;
  if (dense.empty() || dense.byte_size() < cnt * 2) { return out; }
  const auto* p = static_cast<const std::uint16_t*>(dense.contents());
  out.assign(p, p + cnt);
  if (n != nullptr) { *n = N; }
  if (k != nullptr) { *k = K; }
  return out;
}

std::size_t
MetalMiniMaxH3Transformer::lora_cached_bytes() const
{
  std::size_t n = 0;
  for (const LoraSlot& sl : _lora) {
    if (sl.set_ws) { n += sl.set_ws->stats().bytes; }
  }
  return n;
}

std::size_t
MetalMiniMaxH3Transformer::lora_bytes() const
{
  auto fb = [](const LoraFactors& f) {
    return f.a.byte_size() + f.b.byte_size();
  };
  std::size_t n = 0;
  for (const LoraSlot& sl : _lora) {
    for (const auto* v : {&sl.blocks, &sl.refiner}) {
      for (const BlockLora& bl : *v) {
        n += fb(bl.qkv) + fb(bl.out) + fb(bl.fc1) + fb(bl.fc2) +
             fb(bl.adaln);
      }
    }
    n += fb(sl.final_adaln);
    // A live curve branch's product B A, held in the trunk.
    for (const SharedBuffer& w : sl.curve.wc) { n += w.byte_size(); }
    // The timestep MLP's factors (and a flow map's endpoint twin), held
    // on the host in f32.
    for (const lora::HostFactors* h :
         {&sl.time_in, &sl.time_out, &sl.end_in, &sl.end_out}) {
      n += (h->a.size() + h->b.size()) * sizeof(float);
    }
    // Its whole-tensor overwrites (bind_sets_): bf16 projections and
    // heads -- or a projection's int8 ConvRot codes and row scales, as
    // stored -- the AdaLN's f32 differences, DWD's modulation on the host.
    auto lb = [](const Linear& l) {
      return l.w.byte_size() + l.b.byte_size() + l.codes.byte_size() +
             l.cscales.byte_size();
    };
    for (const LoraSlot::SetBlock& sb : sl.set_blocks) {
      n += lb(sb.out) + lb(sb.fc1) + lb(sb.fc2);
    }
    n += lb(sl.set_video_out) + lb(sl.set_audio_out) +
         sl.set_final_norm.byte_size() + sl.pset_final.byte_size();
    for (const SharedBuffer& d : sl.pset) { n += d.byte_size(); }
    n += sl.dwd_norm.size() * sizeof(float);
    // AnyFlow 2.0's curvature heads: A on the GPU, the whole B f32 in
    // CPU memory, and a step's folded B (its A the head's) a step of the
    // run; a plain head LoRA's pair.
    for (const LoraSlot::BasisHead* h : {&sl.basis_video, &sl.basis_audio}) {
      n += fb(h->f) + h->b.size() * sizeof(float);
      for (const LoraFactors& f : h->step) { n += f.b.byte_size(); }
    }
    n += fb(sl.head_video) + fb(sl.head_audio);
  }
  // ...and the set a streamed block's factors are read into.
  for (const BlockLora& bl : _lora_stream) {
    n += fb(bl.qkv) + fb(bl.out) + fb(bl.fc1) + fb(bl.fc2) + fb(bl.adaln);
  }
  return n;
}

namespace {

// The main block an adapter tensor belongs to, or -1: diffusers'
// `transformer_blocks.<i>.`, the release's `blocks.<i>.`, kohya's
// `_blocks_<i>_`. A refiner block is not a main block. `end` is where
// the index ends: the name past it is the projection's in every block.
int
adapter_main_block_(const std::string& n, std::size_t* end)
{
  if (n.find("refiner") != std::string::npos) { return -1; }
  std::size_t p = 0;
  while ((p = n.find("blocks", p)) != std::string::npos) {
    std::size_t q = p + 6;
    p = q;
    if (q + 1 >= n.size() || (n[q] != '.' && n[q] != '_') ||
        std::isdigit((unsigned char)n[q + 1]) == 0) {
      continue;
    }
    int v = 0;
    for (++q; q < n.size() && std::isdigit((unsigned char)n[q]) != 0; ++q) {
      v = v * 10 + (n[q] - '0');
    }
    if (q < n.size() && (n[q] == '.' || n[q] == '_')) {
      *end = q;
      return v;
    }
  }
  return -1;
}

}  // namespace

MetalMiniMaxH3Transformer::LoraFootprint
MetalMiniMaxH3Transformer::lora_footprint(const std::string& path,
                                          int n_layers, const Config* pruned,
                                          const TpShare* tp, MetalCompute* mc)
{
  LoraFootprint fp;
  auto wts = MetalLlamaWeights::open_model(path);
  if (!wts.has_value()) { return fp; }
  // The int8 context the DiT will run (bind_sets_' convrot_native asks
  // the same of it), where the caller names the GPU.
  std::unique_ptr<I8GemmContext> i8;
  if (mc != nullptr && pruned != nullptr && pruned->i8_gemm) {
    i8 = h3_i8_context_(mc, *pruned);
    if (i8 != nullptr && !h3_i8_layout_(i8.get(), *pruned)) { i8.reset(); }
  }
  fp8::Layout own_f8;
  bool own_f8_read = false;
  // What a projection overwrite [N, K] is held as: its int8 ConvRot
  // codes and f32 row scales where the token tier runs it as stored,
  // else the bf16 it is widened to. A RANK holds its share of either
  // (bind_sets_): fc1's rows -- codes and their scales -- or the out
  // projection's and fc2's columns, every row's scale kept; codes cut
  // off a rotation group's edge are held as the bf16 cut.
  const bool rank = tp != nullptr && tp->active();
  auto share = [&](std::size_t b, TpCut cut) {
    if (!rank) { return b; }
    return cut == TpCut::kOut
               ? b * (std::size_t)tp->heads() / (std::size_t)tp->n_heads
               : b * (std::size_t)tp->ffn() / (std::size_t)tp->n_ffn;
  };
  auto set_bytes = [&](const std::string& nm, std::size_t n, TpCut cut) {
    const auto* ti = wts->info(nm);
    const char* off = std::getenv("VPIPE_H3_CONVROT_NATIVE");
    if (i8 == nullptr || ti == nullptr || ti->shape.size() != 2 ||
        !i8->convrot_available() || (off != nullptr && std::atoi(off) == 0)) {
      return share(n * 2, cut);
    }
    const int N = (int)ti->shape[0], K = (int)ti->shape[1];
    if (N < 16 || N % 4 != 0 || K % 256 != 0 ||
        i8->fast_group(K) != I8GemmContext::kTokenGroup) {
      return share(n * 2, cut);
    }
    if (!own_f8_read) {
      own_f8_read = true;
      std::string ferr;
      if (!fp8::scan(*wts, &own_f8, &ferr, /*int8=*/true)) {
        own_f8 = fp8::Layout{};
      }
    }
    const fp8::Weight* fw = own_f8.find(nm);
    if (fw == nullptr || fw->format != fp8::Format::kI8 ||
        fw->rot_group != 256) {
      return share(n * 2, cut);
    }
    const std::size_t rs = (std::size_t)N * 4;
    if (!rank) { return n + rs; }
    const int HD = pruned->head_dim;
    const int k0 = cut == TpCut::kOut   ? tp->head0 * HD
                   : cut == TpCut::kFc2 ? tp->ffn0 : 0;
    const int k1 = cut == TpCut::kOut   ? tp->head1 * HD
                   : cut == TpCut::kFc2 ? tp->ffn1 : 0;
    if (k1 > 0 && (k0 % fw->rot_group != 0 || k1 % fw->rot_group != 0)) {
      return share(n * 2, cut);
    }
    return cut == TpCut::kFc1 ? share(n + rs, cut) : share(n, cut) + rs;
  };
  // A block the adapter names that this DiT does not run: past its count,
  // or -- HyperFlow H3 Flash (Config::flash) -- one the release had and
  // Flash dropped. An adapter names blocks by the RELEASE's index, which
  // on Flash is not the kept one (bind_sets_ skips the dropped).
  auto not_run = [&](int L) {
    if (L < 0) { return false; }
    if (pruned != nullptr && pruned->flash) {
      const int k = pruned->kept_layer(L);
      return k < 0 || (n_layers > 0 && k >= n_layers);
    }
    return n_layers > 0 && L >= n_layers;
  };
  // A PRUNED DiT's AdaLN modules: one f32 [D * (R + 1)] delta a
  // projection (R the curve's width: 8, or Omni's 12),
  // whether the file carries factors or `.diff` / `.diff_b` -- held in
  // the trunk, streamed or not -- plus the patch scratch once.
  auto adaln_ = [](const std::string& n) {
    return n.find("adaln_proj.linear") != std::string::npos ||
           n.find("norm_out.linear") != std::string::npos;
  };
  std::set<std::string> deltas;
  bool patch = false;   // the patch scratch, booked once
  if (pruned != nullptr && pruned->pruned()) {
    for (const std::string& nm : wts->tensor_names()) {
      if (!adaln_(nm)) { continue; }
      const std::size_t p = nm.find(".lora_") != std::string::npos
                                ? nm.find(".lora_")
                            : nm.find(".diff") != std::string::npos
                                ? nm.find(".diff")
                                : std::string::npos;
      if (p == std::string::npos) { continue; }
      std::size_t end = 0;
      const int L = adapter_main_block_(nm, &end);
      if (not_run(L)) { continue; }
      deltas.insert(nm.substr(0, p));
    }
    for (const std::string& mod : deltas) {
      const bool fin = mod.find("final_layer") != std::string::npos ||
                       mod.find("norm_out") != std::string::npos;
      const std::size_t d =
          (std::size_t)(fin ? 2 * pruned->hidden : pruned->adaln_out());
      fp.whole += d * (std::size_t)(pruned->time_dim + 1) * 4;
    }
    if (!deltas.empty()) {
      fp.whole += (std::size_t)std::max(pruned->adaln_out(),
                                        2 * pruned->hidden) *
                  (std::size_t)(pruned->time_dim + 1) * 4;
      patch = true;
    }
    // The released MLP, to the host in f32, for an adapter that moves
    // the embedding (its tables are the denoise's: off_curve_bytes).
    if (moves_time_embedding(path) && !pruned->time_mlp_dir.empty()) {
      if (auto m = MetalLlamaWeights::open_model(pruned->time_mlp_dir)) {
        for (const char* nm : {"time_embedder.proj_in.weight",
                               "time_embedder.proj_in.bias",
                               "time_embedder.proj_out.weight",
                               "time_embedder.proj_out.bias"}) {
          if (const auto* ti = m->info(nm)) {
            std::size_t n = 1;
            for (auto x : ti->shape) { n *= (std::size_t)x; }
            fp.whole += n * 4;
          }
        }
      }
    }
  }
  const bool skip_adaln = pruned != nullptr && pruned->pruned();
  // A factor is `<module><mark>...weight`: peft's `.lora_A.[x.]weight`,
  // kohya's `.lora_down.weight`; an FP8 factor's scale is not one.
  static const char* const kA[] = {".lora_A.", ".lora_down.", ".lora_a."};
  static const char* const kB[] = {".lora_B.", ".lora_up.", ".lora_b."};
  auto mark = [](const std::string& n, const char* const* m, std::size_t k) {
    for (std::size_t i = 0; i < k; ++i) {
      const std::size_t p = n.find(m[i]);
      if (p != std::string::npos) { return p; }
    }
    return std::string::npos;
  };
  std::size_t main = 0;
  int af_steps = -1, af_basis = 0;   // an AnyFlow 2.0 file's, read once
  std::map<std::string, std::size_t> per_role;   // largest across blocks
  std::map<std::string, int> fused;              // q|k|v ranks summed
  // On a RELEASED DiT an AdaLN module over the pruned form's 8-D point
  // is a CURVE branch (bind_curves_), held as its f32 product B A
  // [D, 8] in the trunk, not as factors -- and not at all when its B is
  // zero, which the header cannot tell, so it is booked as live.
  auto curve_mod = [&](const std::string& mod) {
    for (const char* a : {".lora_A.weight", ".lora_down.weight"}) {
      if (const auto* ai = wts->info(mod + a)) {
        return ai->shape.size() == 2 && ai->shape[1] == 8;
      }
    }
    return false;
  };
  const std::string kCurveB = ".adaln_proj.linear.curve_B.weight";
  // TaoMate-H3's factors are `<module>.lora_a` / `.lora_b`, no `.weight`
  // (lora::Adapter's tail marks): counted as the others.
  auto tail = [](const std::string& n, const char* t) {
    const std::size_t k = std::strlen(t);
    return n.size() > k && n.compare(n.size() - k, k, t) == 0
               ? n.size() - k
               : std::string::npos;
  };
  for (const std::string& nm : wts->tensor_names()) {
    const auto* ti = wts->info(nm);
    const std::size_t ta = tail(nm, ".lora_a"), tb = tail(nm, ".lora_b");
    if (ti == nullptr ||
        ((nm.size() < 7 || nm.compare(nm.size() - 7, 7, ".weight") != 0) &&
         ta == std::string::npos && tb == std::string::npos)) {
      continue;
    }
    const std::size_t pa = ta != std::string::npos
                               ? ta
                               : mark(nm, kA, std::size(kA));
    const std::size_t pb = pa != std::string::npos ? std::string::npos
                           : tb != std::string::npos
                               ? tb
                               : mark(nm, kB, std::size(kB));
    const bool curve_b =
        !skip_adaln && nm.size() > kCurveB.size() &&
        nm.compare(nm.size() - kCurveB.size(), kCurveB.size(), kCurveB) ==
            0;
    if (pa == std::string::npos && pb == std::string::npos && !curve_b) {
      continue;
    }
    if (skip_adaln && adaln_(nm)) { continue; }   // counted above
    std::size_t end = 0;
    const int L = adapter_main_block_(nm, &end);
    if (not_run(L)) { continue; }
    if (!skip_adaln && adaln_(nm) &&
        (curve_b ||
         curve_mod(nm.substr(0, pa != std::string::npos ? pa : pb)))) {
      if ((curve_b || pb != std::string::npos) && !ti->shape.empty()) {
        fp.whole += (std::size_t)ti->shape[0] * 8 * 4;
      }
      continue;
    }
    std::size_t n = 1;
    for (auto d : ti->shape) { n *= (std::size_t)d; }
    // bf16 factors, but the timestep MLP's (a flow map's endpoint twin
    // included): those stay f32 on the host (lora::HostFactors).
    const bool host = nm.find("time_embedder") != std::string::npos;
    std::size_t b = n * (host ? 4 : 2);
    // AnyFlow 2.0's curvature heads (bind_basis_heads_): B [basis * N,
    // rank] held whole in f32, and a step's mix of it, bf16 [N, rank], a
    // step of the run -- booked at the release's step count; a longer run
    // (`steps`, a config's sigmas) folds ~N x rank x 2 bytes more a step.
    if (pb != std::string::npos &&
        nm.find("proj_out.basis_proj") != std::string::npos) {
      if (af_steps < 0) {
        AnyFlow2 a;
        af_steps = anyflow2_of(path, &a, nullptr) ? a.steps : 0;
        af_basis = a.basis;
      }
      b = n * 4 + (af_basis > 0 ? n * 2 / (std::size_t)af_basis : 0) *
                      (std::size_t)std::max(af_steps, 1);
    }
    // A RANK's share of a split projection's factor (tp_cut_lora_), in a
    // main or refiner block: q|k|v's and fc1's B to its rows, the out
    // projection's and fc2's A to its columns -- whole multiples of the
    // share's heads and rows, so exact.
    if (tp != nullptr && tp->active() &&
        (L >= 0 || nm.find("refiner") != std::string::npos)) {
      const std::string mod = nm.substr(0, pa != std::string::npos ? pa : pb);
      auto ends = [&](std::initializer_list<const char*> xs) {
        for (const char* x : xs) {
          const std::size_t k = std::strlen(x);
          if (mod.size() >= k && mod.compare(mod.size() - k, k, x) == 0) {
            return true;
          }
        }
        return false;
      };
      const bool heads_b = ends({"qkv_proj", "to_q", "to_k", "to_v"});
      const bool ffn_b = ends({"fc1", "ff.net.0.proj", "ff_net_0_proj"});
      const bool heads_a = ends({"out_proj", "to_out.0", "to_out_0"});
      const bool ffn_a = ends({"fc2", "ff.net.2", "ff_net_2"});
      const bool is_b = pb != std::string::npos;
      if ((is_b && heads_b) || (!is_b && heads_a)) {
        b = b * (std::size_t)tp->heads() / (std::size_t)tp->n_heads;
      } else if ((is_b && ffn_b) || (!is_b && ffn_a)) {
        b = b * (std::size_t)tp->ffn() / (std::size_t)tp->n_ffn;
      }
    }
    fp.whole += b;
    if (L >= 0) {
      main += b;
      std::size_t& most = per_role[nm.substr(end)];
      most = std::max(most, b);
    }
    if (pa != std::string::npos && !ti->shape.empty()) {
      const int r = (int)ti->shape[0];
      const std::string mod = nm.substr(0, pa);
      const bool qkv = mod.size() >= 4 &&
                       (mod.compare(mod.size() - 4, 4, "to_q") == 0 ||
                        mod.compare(mod.size() - 4, 4, "to_k") == 0 ||
                        mod.compare(mod.size() - 4, 4, "to_v") == 0);
      const int w = qkv ? (fused[mod.substr(0, mod.size() - 4)] += r) : r;
      fp.rank = std::max(fp.rank, w);
    }
  }
  // WHOLE-TENSOR OVERWRITES (bind_sets_), held resident beside the
  // factors whether the blocks stream or not: projections and heads at
  // bf16, an AdaLN's as its f32 difference [d * 8 + d] once a module,
  // DWD's modulation f32 on the host. The pixel head is vae-decode's.
  for (const std::string& nm : wts->tensor_names()) {
    if (nm.find(".lora_") != std::string::npos ||
        nm.find(".curve_") != std::string::npos ||
        nm.compare(0, 18, "dwd_pixel_refiner.") == 0) {
      continue;
    }
    const auto* ti = wts->info(nm);
    if (ti == nullptr) { continue; }
    auto ends = [&](const char* x) {
      const std::size_t k = std::strlen(x);
      return nm.size() >= k && nm.compare(nm.size() - k, k, x) == 0;
    };
    std::size_t n = 1;
    for (auto d : ti->shape) { n *= (std::size_t)d; }
    // Both spellings bind_sets_ reads: the diffusers one and this
    // model's own (DWD UltraFrame's; an int8 projection widened to bf16,
    // its scale and record ComfyUI's bookkeeping, held as nothing).
    std::size_t end = 0;
    const int L = nm.compare(0, 19, "transformer_blocks.") == 0 ||
                          nm.compare(0, 7, "blocks.") == 0
                      ? adapter_main_block_(nm, &end) : -1;
    if (not_run(L)) { continue; }
    if ((L >= 0 && ends(".adaln_proj.linear.weight")) ||
        nm == "norm_out.linear.weight" ||
        nm == "final_layer.adaln_proj.linear.weight") {
      const std::size_t rw =
          pruned != nullptr && pruned->pruned() ? pruned->time_dim : 8;
      if (!ti->shape.empty()) {
        fp.whole += (std::size_t)ti->shape[0] * (rw + 1) * 4;
      }
      if (!patch && pruned != nullptr && pruned->pruned()) {
        fp.whole += (std::size_t)std::max(pruned->adaln_out(),
                                          2 * pruned->hidden) * (rw + 1) * 4;
        patch = true;
      }
    } else if (nm == "dwd_norm_out.linear.weight" ||
               nm == "dwd_norm_out.linear.bias") {
      fp.whole += n * 4;
    } else if (L >= 0 && (ends(".attn.to_out.0.weight") ||
                          ends(".ff.net.0.proj.weight") ||
                          ends(".ff.net.2.weight") ||
                          ends(".attn.out_proj.weight") ||
                          ends(".mlp.fc1.weight") ||
                          ends(".mlp.fc2.weight"))) {
      // A RANK holds its cut of a block's projection overwrite
      // (tp_cut_lora_, or as bind_sets_ read its int8 codes): the out
      // projection's columns over its heads, fc1's rows and fc2's
      // columns over its feed-forward rows.
      const TpCut cut =
          ends(".attn.to_out.0.weight") || ends(".attn.out_proj.weight")
              ? TpCut::kOut
          : ends(".ff.net.0.proj.weight") || ends(".mlp.fc1.weight")
              ? TpCut::kFc1
              : TpCut::kFc2;
      fp.whole += ends(".attn.to_out.0.weight") ||
                          ends(".ff.net.0.proj.weight") ||
                          ends(".ff.net.2.weight")
                      ? share(n * 2, cut)
                      : set_bytes(nm, n, cut);
    } else if (nm == "norm_out.norm.weight" || nm == "proj_out.weight" ||
               nm == "proj_out.bias" || nm == "audio_proj_out.weight" ||
               nm == "audio_proj_out.bias" ||
               nm == "final_layer.norm.weight" ||
               nm == "final_layer.video_out.weight" ||
               nm == "final_layer.video_out.bias" ||
               nm == "final_layer.audio_out.weight" ||
               nm == "final_layer.audio_out.bias") {
      fp.whole += n * 2;
    }
  }
  std::size_t set = 0;
  for (const auto& [role, b] : per_role) { set += b; }
  fp.streamed = main > 0 ? fp.whole - main + set : fp.whole;
  return fp;
}

bool
MetalMiniMaxH3Transformer::moves_time_embedding(const std::string& path)
{
  for (const char* m : {"time_embedder.linear_", "time_embedder.proj_",
                        "endpoint_time_embedder"}) {
    if (lora::Adapter::file_touches(path, m)) { return true; }
  }
  return false;
}

std::size_t
MetalMiniMaxH3Transformer::off_curve_bytes(const Config& c, int max_rows)
{
  if (!c.pruned() || max_rows <= 0) { return 0; }
  const std::size_t T = (std::size_t)max_rows;
  const std::size_t D = (std::size_t)c.adaln_out();
  const std::size_t FD = (std::size_t)(2 * c.hidden);
  // The released embedding's width: the architecture's, 2688 on H3.
  const std::size_t M = 2688;
  return T * D * 2 * (std::size_t)c.n_layers + T * FD * 2 +   // tables
         D * M * 2 +                                          // one block
         T * M * 2;                                           // the rows
}

int
MetalMiniMaxH3Transformer::lora_modules(int slot) const
{
  return (slot >= 0 && (std::size_t)slot < _lora.size())
      ? _lora[(std::size_t)slot].modules : 0;
}

void
MetalMiniMaxH3Transformer::set_lora_scale(int slot, float s)
{
  if (slot >= 0 && (std::size_t)slot < _lora.size()) {
    _lora[(std::size_t)slot].scale = s;
  }
}

// A trainer's adapter: the module walk bind_lora_ does for a file, asking
// `fn` instead. Appended after every file's slot, so the scratch's earlier
// regions keep their places.
int
MetalMiniMaxH3Transformer::bind_live_lora(const LiveLoraFn& fn, int* slot,
                                          std::string* err)
{
  auto no = [&](std::string m) {
    if (err != nullptr) { *err = "minimax-h3 live lora: " + std::move(m); }
    return 0;
  };
  if (!fn) { return no("no factors"); }
  if ((int)_lora.size() >= kMaxLoraSlots) {
    return no(fmt("all {} adapter slots are taken", kMaxLoraSlots)());
  }
  if (!_fn_gemm_acc.valid()) {
    return no("this build has no accumulating GEMM for an adapter");
  }
  // A RANK binds factors already at its share's widths (a split training
  // run's: its adapter's share, train::LoraParams::set_cuts) -- the
  // shapes asked below are the share's, as the model's are.
  const Config& c = _cfg;
  const int H = c.hidden, I = c.inner(), F = c.ffn;
  LoraSlot sl;
  sl.scale = 1.0f;
  int bound = 0;
  auto ask = [&](const std::string& m, int n, int k, LoraFactors& f) {
    LoraFactors x;
    if (!fn(m, n, k, &x) || x.empty()) { return; }
    if (x.banded() && !_fn_gemm_acc_band.valid()) { return; }
    f = std::move(x);
    ++bound;
    if (f.banded()) { ++sl.banded; }
    sl.max_rank = std::max(sl.max_rank, f.rank);
  };
  auto walk = [&](const std::string& p, BlockLora& bl) {
    ask(p + "attn.qkv_proj", 3 * I, H, bl.qkv);
    ask(p + "attn.out_proj", H, I, bl.out);
    ask(p + "mlp.fc1", 2 * F, H, bl.fc1);
    ask(p + "mlp.fc2", H, F, bl.fc2);
  };
  sl.blocks.resize((std::size_t)c.n_layers);
  for (int i = 0; i < c.n_layers; ++i) {
    walk(blk_("blocks.", i, ""), sl.blocks[(std::size_t)i]);
  }
  sl.refiner.resize((std::size_t)c.n_refiner);
  for (int i = 0; i < c.n_refiner; ++i) {
    walk(blk_("token_refiner.blocks.", i, ""), sl.refiner[(std::size_t)i]);
  }
  if (bound == 0) { return no("no module bound"); }
  sl.modules = bound;
  sl.rank_prefix = _lora_rank_total;
  _lora_rank_total += sl.max_rank;
  _lora.push_back(std::move(sl));
  // A streamed DiT's spill tables are per slot: this one spills nothing.
  if (_lora_spill.size() < _lora.size()) { _lora_spill.resize(_lora.size()); }
  if (_lora_stream.size() < _lora.size()) {
    _lora_stream.resize(_lora.size());
  }
  // The [rows, rank] scratch is sized by the slots: rebuilt next forward.
  _s.seq = -1;
  if (slot != nullptr) { *slot = (int)_lora.size() - 1; }
  return bound;
}

void
MetalMiniMaxH3Transformer::release_live_lora(int slot)
{
  if (slot < 0 || (std::size_t)slot >= _lora.size()) { return; }
  if ((std::size_t)slot + 1 == _lora.size()) {
    _lora_rank_total = _lora[(std::size_t)slot].rank_prefix;
    _lora.pop_back();
    if (_lora_spill.size() > _lora.size()) { _lora_spill.resize(_lora.size()); }
    if (_lora_stream.size() > _lora.size()) {
      _lora_stream.resize(_lora.size());
    }
    _s.seq = -1;
    return;
  }
  // Not the last: keep its place, read nothing of it again.
  LoraSlot& sl = _lora[(std::size_t)slot];
  for (BlockLora& b : sl.blocks) { b = BlockLora{}; }
  for (BlockLora& b : sl.refiner) { b = BlockLora{}; }
  sl.scale = 0.0f;
  sl.modules = 0;
}

float
MetalMiniMaxH3Transformer::lora_scale(int slot) const
{
  return (slot >= 0 && (std::size_t)slot < _lora.size())
      ? _lora[(std::size_t)slot].scale : 0.0f;
}

// Which tile runs t = x A^T. Its N is the RANK, so this is purely a rank
// question: the 64-wide tile fits rank 64 without half of it hanging past
// N, and the 128-wide one takes over as soon as there is a second tile's
// worth of rank to fill.
//
// MEASURED on M5 at H3's four projection shapes, 9382 rows
// (minimax_h3_blocks.lora_route_sweep, arms interleaved and all warmed
// before any is timed). ms for the four shapes SUMMED, steel -> best mma:
//
//   rank  64   11.47 -> 7.11 ms  (1.61x, 64-wide)
//   rank 128   21.67 -> 7.42 ms  (2.92x, 128-wide)
//   rank 384   64.75 -> 26.02 ms (2.49x, 128-wide)
//
// This half wins at EVERY rank and every shape, which is what makes it
// the unconditional part: the GEMM reads the whole [M, K] activation to
// produce [M, rank], so its ceiling is that one stream (~9.6 TFLOP/s at
// rank 64 on this machine's bandwidth) and steel's 32-wide output tile
// re-reads x once per tile to get nowhere near it.
//
// The 64/128 threshold is worth its own line because the wrong side of
// it gives most of the win back: at rank 128 the 64-wide tile totals
// 13.77 ms against the 128-wide tile's 7.42, and nearly all of that gap
// is fc2 alone (8.25 vs 3.31), whose K = ffn = 14336 is the deepest
// contraction here. A half-empty tile costs least where K is shallow.
const metal_compute::ComputeFunction*
MetalMiniMaxH3Transformer::lora_route_a_(int rank) const
{
  if (_lora_mma_off) { return nullptr; }
  const metal_compute::ComputeFunction* f =
      (rank <= 64) ? &_fn_lora_a64 : &_fn_lora_a128;
  if (!f->valid()) { f = &_fn_lora_a128; }
  return f->valid() ? f : nullptr;
}

// Which tile runs y += t B^T as its OWN dispatch -- or none, which means
// steel. Reached only where the fold in gemm_mma_ declined: an i8 or
// split-K base, a tn2 tile, a contraction past the fold's K ceiling, or
// no matrix cores at all. Where the fold applies there is no second
// dispatch to route.
//
// Here the contraction depth IS the rank, and at rank 64 that is too
// shallow for the matrix units to beat a kernel that is simply streaming
// y. This GEMM reads and writes the full [M, N] output, so at rank 64 its
// arithmetic intensity is r/2 = 32 flops/byte and steel already runs it
// at ~107 GB/s -- about 70% of what this machine has. There is no
// headroom for a different multiplier to find, and matmul2d's wider tiles
// re-read the operands enough to LOSE:
//
//   rank  64  qkv  steel 7.51 ms | mma128 13.49 | mma256 12.30
//   rank  64  fc1  steel 10.61   | mma128 19.77 | mma256 19.69
//   rank 128  qkv  steel 14.01   | mma128 13.11 | mma256  7.89
//   rank 384  qkv  steel 40.93   | mma128 11.88 | mma256 13.98
//
// so rank 64 stays on steel and rank >= 128 goes to matmul2d.
//
// Not taken, and measured: at rank 64 the two NARROW-N shapes (o and
// fc2, N = 5376) do give matmul2d a 6-9% edge -- it is only the wide
// ones that lose, and they lose by 1.8x. A rule with N in it would
// collect that, and it is left out on purpose: 6-9% of the second GEMM
// at half the shapes is 0.3 ms in a block that spends 694, and the
// second dimension would have to be re-measured on every future GPU
// alongside the first. The tile
// then INVERTS with rank -- 256-wide leads at 128 by 1.17-1.66x over the
// four shapes, 128-wide leads at 384 by 1.15-1.19x -- consistently enough
// at both ranks and all four shapes to be a rank effect rather than
// noise. Where between 128 and 384 it crosses is NOT measured; 256 is the
// midpoint and the only ranks that ship today are 64, 128 and the stacked
// 384, so nothing in the tree currently lands on the guess.
const metal_compute::ComputeFunction*
MetalMiniMaxH3Transformer::lora_route_b_(int rank, int N) const
{
  (void)N;   // shape-independent so far: all four projections agreed.
  if (rank < 128) { return nullptr; }
  const metal_compute::ComputeFunction* f =
      (rank >= 256) ? &_fn_lora_b128 : &_fn_lora_b256;
  return f->valid() ? f : nullptr;
}

void
MetalMiniMaxH3Transformer::curve_coords(const std::vector<float>& table,
                                        int knots,
                                        const std::vector<float>& t,
                                        float* out, int width)
{
  const std::size_t W = (std::size_t)width;
  for (std::size_t i = 0; i < t.size(); ++i) {
    // f32 throughout, as the reference's float tensors: pos = t * 1024,
    // lo = floor clamped to knots - 2, w = pos - lo.
    const float pos = t[i] * (float)(knots - 1);
    int lo = (int)std::floor(pos);
    lo = std::max(0, std::min(lo, knots - 2));
    const float w = pos - (float)lo;
    const float* a = table.data() + (std::size_t)lo * W;
    const float* b = a + W;
    for (int k = 0; k < width; ++k) {
      // torch.lerp's two-sided form: exact at both ends.
      const float d = b[k] - a[k];
      out[i * W + (std::size_t)k] =
          w < 0.5f ? a[k] + w * d : b[k] - d * (1.0f - w);
    }
  }
}

// AdaLN curve branches (see CurveSet). The file names them in either
// spelling of the model -- `transformer_blocks.N.` (diffusers) or
// `blocks.N.` -- under `transformer.` / `diffusion_model.` or bare, and
// the curve TABLE is a tensor `adaln_t_table` in the file itself or a
// file beside it: `adaln_t_table.bin` (raw little-endian f32, what the
// release's download script writes) or `adaln_t_table.safetensors`.
//
// Two spellings of the FACTORS. The release's own file says `curve_A`
// / `curve_B`. An adapter TRAINED on ComfyUI's pruned form -- LMS Sharp
// v1.0 as Alissonerdx publishes it, which Open-H3-Regenerate-2K-IC
// installs -- writes its AdaLN modules as ordinary LoRA factors over the
// 8-D point (`lora_A` [r, 8]; `lora_down` / `lora_up`, with an `.alpha`
// beside them, alike). On a pruned DiT that point IS the projection's
// input and they bind as a plain adapter; on a released one they are
// curve branches, as the release's sharp.py installs them. Only an
// 8-wide A is one: a released AdaLN module's A is [r, time_dim].
bool
MetalMiniMaxH3Transformer::bind_curves_(const std::string& path,
                                        LoraSlot& slot, bool* took,
                                        std::string* err)
{
  *took = false;
  auto no = [&](std::string m) {
    if (err != nullptr) { *err = "minimax-h3 curve branches: " + m; }
    return false;
  };
  const bool lora_ok = !_cfg.pruned();
  if (!lora::Adapter::file_touches(path, ".curve_A.") &&
      !(lora_ok &&
        lora::Adapter::file_touches(path, "adaln_proj.linear.lora_"))) {
    return true;
  }
  std::shared_ptr<WeightSet> ws = WeightSet::open(path, nullptr);
  if (!ws) { return no("cannot open '" + path + "'"); }
  const Config& c = _cfg;
  const int D = c.adaln_out();
  struct Spell {
    const char* a;
    const char* b;
    bool        lora;
  };
  static const Spell kSpell[] = {
      {".adaln_proj.linear.curve_A.weight",
       ".adaln_proj.linear.curve_B.weight", false},
      {".adaln_proj.linear.lora_A.weight",
       ".adaln_proj.linear.lora_B.weight", true},
      {".adaln_proj.linear.lora_down.weight",
       ".adaln_proj.linear.lora_up.weight", true},
  };
  auto ends = [](const std::string& n, const std::string& x) {
    return n.size() > x.size() &&
           n.compare(n.size() - x.size(), x.size(), x) == 0;
  };
  auto layer_of = [&](std::string k) {
    for (const char* pre : {"model.diffusion_model.", "diffusion_model.",
                            "transformer."}) {
      const std::string ps(pre);
      if (k.compare(0, ps.size(), ps) == 0) { k = k.substr(ps.size()); }
    }
    for (const char* blk : {"transformer_blocks.", "blocks."}) {
      const std::string bs(blk);
      if (k.compare(0, bs.size(), bs) == 0) {
        const std::string idx = k.substr(bs.size());
        if (!idx.empty() &&
            idx.find_first_not_of("0123456789") == std::string::npos) {
          return std::atoi(idx.c_str());
        }
      }
    }
    return -1;
  };
  std::vector<std::string> an((std::size_t)c.n_layers),
      bn((std::size_t)c.n_layers), aln((std::size_t)c.n_layers);
  std::vector<char> from_lora((std::size_t)c.n_layers, 0);
  int unplaced = 0;
  for (const std::string& n : ws->src().tensor_names()) {
    for (const Spell& sp : kSpell) {
      if (sp.lora && !lora_ok) { continue; }
      const std::string A(sp.a), B(sp.b);
      const bool is_a = ends(n, A);
      const bool is_b = ends(n, B);
      if (!is_a && !is_b) { continue; }
      // A LoRA-spelled branch is found from its A, the one that says it
      // is a curve: B and the alpha follow from the name.
      if (sp.lora) {
        const auto* ai = ws->src().info(n);
        if (!is_a || ai == nullptr || ai->shape.size() != 2 ||
            ai->shape[1] != 8) {
          break;
        }
      }
      const std::string stem = n.substr(0, n.size() - (is_a ? A : B).size());
      const int layer = layer_of(stem);
      if (layer < 0 || layer >= c.n_layers) {
        ++unplaced;
        break;
      }
      const std::size_t L = (std::size_t)layer;
      (is_a ? an : bn)[L] = n;
      if (sp.lora) {
        bn[L] = stem + B;
        const std::string al = stem + ".adaln_proj.linear.alpha";
        if (ws->src().info(al) != nullptr) { aln[L] = al; }
        from_lora[L] = 1;
      }
      break;
    }
  }
  // Outside this DiT's blocks is SKIPPED and said, as an adapter's
  // unmatched modules are: a DiT built with fewer blocks (a test's) is
  // not a reason to refuse the rest.
  if (unplaced != 0 && _mc->session() != nullptr) {
    _mc->session()->info(fmt("MetalMiniMaxH3Transformer: '{}' names {} "
                             "curve tensors outside this DiT's {} blocks; "
                             "skipped", path, unplaced, c.n_layers));
  }

  CurveSet& cs = slot.curve;
  cs = CurveSet{};
  cs.lora_layers = std::move(from_lora);
  // B A per block, in double: [D, 8]. A branch whose B is all zero adds
  // nothing at any timestep and is dropped -- Open-H3-Regenerate-2K's 50
  // are all zero (LMS Sharp v1.0's curve_B as shipped), so that file
  // binds as an exact no-op and needs no table.
  std::vector<SharedBuffer> wc((std::size_t)c.n_layers);
  int zero = 0;
  for (int L = 0; L < c.n_layers; ++L) {
    const std::string& a_nm = an[(std::size_t)L];
    const std::string& b_nm = bn[(std::size_t)L];
    if (a_nm.empty() != b_nm.empty()) {
      return no(fmt("block {} has only one of curve_A / curve_B", L)());
    }
    if (a_nm.empty()) { continue; }
    const auto* ai = ws->src().info(a_nm);
    const auto* bi = ws->src().info(b_nm);
    if (ai == nullptr || bi == nullptr || ai->shape.size() != 2 ||
        bi->shape.size() != 2 || ai->shape[1] != 8 ||
        bi->shape[0] != D || bi->shape[1] != ai->shape[0]) {
      return no(fmt("block {}'s curve branch is not A [r, 8], B [{}, r]", L,
                    D)());
    }
    const int r = (int)ai->shape[0];
    std::vector<float> A, B;
    if (!to_host_f32_(*ws, _mc, a_nm, A) || !to_host_f32_(*ws, _mc, b_nm, B)) {
      return no(fmt("cannot read block {}'s curve branch", L)());
    }
    if (std::all_of(B.begin(), B.end(), [](float v) { return v == 0.0f; })) {
      ++zero;
      continue;
    }
    // A kohya-style `.alpha` scales the branch by alpha / rank, as it
    // does a LoRA module; without one the factors stand as they are.
    double mul = 1.0;
    if (!aln[(std::size_t)L].empty()) {
      std::vector<float> al;
      if (!to_host_f32_(*ws, _mc, aln[(std::size_t)L], al) || al.empty()) {
        return no(fmt("cannot read block {}'s curve alpha", L)());
      }
      mul = (double)al[0] / (double)r;
    }
    SharedBuffer w = _mc->make_shared_buffer((std::size_t)D * 8 * 4);
    if (w.empty()) { return no("allocation failed"); }
    auto* wp = static_cast<float*>(w.contents());
    for (int j = 0; j < D; ++j) {
      const float* br = B.data() + (std::size_t)j * r;
      for (int k = 0; k < 8; ++k) {
        double acc = 0.0;
        for (int q = 0; q < r; ++q) {
          acc += (double)br[q] * (double)A[(std::size_t)q * 8 + k];
        }
        wp[(std::size_t)j * 8 + k] = (float)(acc * mul);
      }
    }
    wc[(std::size_t)L] = std::move(w);
    ++cs.branches;
    cs.rank = std::max(cs.rank, r);
  }
  *took = cs.branches + zero > 0;
  if (cs.branches == 0) {
    if (_mc->session() != nullptr && zero > 0) {
      const bool spelled =
          std::any_of(cs.lora_layers.begin(), cs.lora_layers.end(),
                      [](char t) { return t != 0; });
      _mc->session()->info(fmt(
          "MetalMiniMaxH3Transformer: '{}': {} AdaLN curve branches{}, "
          "every one with B = 0 -- they add nothing, so none is bound",
          path, zero,
          spelled ? " (LoRA factors over the pruned form's 8-D point)"
                  : ""));
    }
    return true;
  }

  // The table, needed only now that something reads it.
  if (ws->src().info("adaln_t_table") != nullptr) {
    if (!to_host_f32_(*ws, _mc, "adaln_t_table", cs.table)) {
      return no("cannot read adaln_t_table in '" + path + "'");
    }
  } else {
    const std::filesystem::path dir =
        std::filesystem::path(path).parent_path();
    const std::filesystem::path bin = dir / "adaln_t_table.bin";
    const std::filesystem::path st = dir / "adaln_t_table.safetensors";
    std::error_code ec;
    if (std::filesystem::is_regular_file(bin, ec)) {
      std::ifstream f(bin, std::ios::binary | std::ios::ate);
      const std::streamsize bytes = f ? (std::streamsize)f.tellg() : 0;
      if (bytes <= 0 || bytes % 32 != 0) {
        return no(fmt("'{}' is {} bytes, not rows of 8 f32", bin.string(),
                      (long long)bytes)());
      }
      cs.table.resize((std::size_t)bytes / 4);
      f.seekg(0);
      f.read(reinterpret_cast<char*>(cs.table.data()), bytes);
    } else if (std::filesystem::is_regular_file(st, ec)) {
      std::shared_ptr<WeightSet> tw = WeightSet::open(st.string(), nullptr);
      if (!tw || !to_host_f32_(*tw, _mc, "adaln_t_table", cs.table)) {
        return no("cannot read adaln_t_table from '" + st.string() + "'");
      }
    } else {
      return no(fmt(
          "'{}' carries AdaLN curve branches but no curve table: they read "
          "an 8-D point off `adaln_t_table` (1025 x 8; ComfyUI's pruned "
          "MiniMax-H3 checkpoints carry it), and neither the file nor "
          "adaln_t_table.bin / .safetensors beside it has one", path)());
    }
  }
  if (cs.table.size() < 16 || cs.table.size() % 8 != 0) {
    return no(fmt("the curve table has {} values, not rows of 8",
                  cs.table.size())());
  }
  cs.knots = (int)(cs.table.size() / 8);
  if (!_fn_curve_add.valid()) {
    if (!_lib_regen.valid()) {
      _lib_regen = _mc->load_library("minimax_h3_regenerate_bf16");
    }
    _fn_curve_add = _lib_regen.function("h3_adaln_curve_add_f16");
    if (!_fn_curve_add.valid()) {
      return no("h3_adaln_curve_add_f16 is missing from this build");
    }
  }
  cs.wc = std::move(wc);
  if (_mc->session() != nullptr) {
    _mc->session()->info(fmt(
        "MetalMiniMaxH3Transformer: '{}': {} AdaLN curve branches (rank {}, "
        "a {}-knot table) at scale {:.3g}, B A held f32 ({} MB)", path,
        cs.branches, cs.rank, cs.knots, slot.scale,
        ((std::size_t)cs.branches * D * 8 * 4) >> 20));
  }
  return true;
}

bool
MetalMiniMaxH3Transformer::curve_live_(int L) const
{
  for (const LoraSlot& sl : _lora) {
    if (!sl.curve.empty() && sl.scale != 0.0f &&
        (std::size_t)L < sl.curve.wc.size() &&
        !sl.curve.wc[(std::size_t)L].empty()) {
      return true;
    }
  }
  return false;
}

void
MetalMiniMaxH3Transformer::curve_apply_(ComputeEncoder& enc, int L,
                                        const SharedBuffer& mod, int n_t)
{
  const int D = _cfg.adaln_out();
  int ci = 0;
  for (const LoraSlot& sl : _lora) {
    if (sl.curve.empty()) { continue; }
    const int at = ci++;
    if (sl.scale == 0.0f || (std::size_t)L >= sl.curve.wc.size() ||
        sl.curve.wc[(std::size_t)L].empty() || n_t != _curve_n_t) {
      continue;
    }
    enc.set_function(_fn_curve_add);
    enc.set_buffer(0, mod);
    enc.set_buffer(1, sl.curve.wc[(std::size_t)L]);
    enc.set_buffer(2, _curve_coords, (std::size_t)at * n_t * 8 * 4);
    enc.set_constant(3, D);
    enc.set_constant(4, n_t);
    enc.set_constant(5, sl.scale);
    enc.dispatch({(unsigned)D, (unsigned)n_t, 1}, {256, 1, 1});
    _flops.add(2ull * (std::uint64_t)D * 8 * (std::uint64_t)n_t);
  }
}

void
MetalMiniMaxH3Transformer::pruned_mod_(ComputeEncoder& enc,
                                       const PrunedAdaln& p, int L,
                                       const SharedBuffer& out, int n_t,
                                       int D, const SharedBuffer* res,
                                       std::size_t res_off)
{
  // The live slots' deltas for this projection, added to the weight and
  // the bias in f32, slot by slot, into the patch scratch -- which the
  // projection then reads as F32. Serial dispatches on one encoder, so a
  // block's patch is read before the next block's overwrites it.
  const int R = _cfg.time_dim;
  const std::size_t nw = (std::size_t)D * R;
  bool first = true;
  // A slot's overwrites (pset, bind_sets_) are its difference from the
  // trunk's weight, added WHOLE -- at 1, not the slot's strength -- while
  // the slot is live.
  for (const LoraSlot& sl : _lora) {
    for (int kind = 0; kind < 2; ++kind) {
      const auto& per = kind == 0 ? sl.pdelta : sl.pset;
      const SharedBuffer& fin = kind == 0 ? sl.pdelta_final : sl.pset_final;
      const SharedBuffer* dp =
          L < 0 ? &fin
                : (std::size_t)L < per.size() ? &per[(std::size_t)L]
                                              : nullptr;
      if (dp == nullptr || dp->empty() || sl.scale == 0.0f ||
          _padaln_patch.empty()) {
        continue;
      }
      const SharedBuffer& d = *dp;
      const float s = kind == 0 ? sl.scale : 1.0f;
      for (int part = 0; part < 2; ++part) {
        const int n = part == 0 ? (int)nw : D;
        const std::size_t off = part == 0 ? 0 : nw * 4;
        enc.set_function(_fn_pruned_patch);
        enc.set_buffer(0, _padaln_patch, off);
        enc.set_buffer(1, part == 0 ? p.w : p.b);
        enc.set_buffer(2, d, off);
        enc.set_constant(3, n);
        enc.set_constant(4, p.dtype);
        enc.set_constant(5, s);
        enc.set_constant(6, first ? 1 : 0);
        enc.dispatch({(unsigned)n, 1, 1}, {256, 1, 1});
      }
      first = false;
    }
  }
  enc.set_function(res != nullptr ? _fn_pruned_res : _fn_pruned_mod);
  enc.set_buffer(0, out);
  if (res != nullptr) { enc.set_buffer(7, *res, res_off); }
  enc.set_constant(res != nullptr ? 8 : 7, R);
  if (first) {
    enc.set_buffer(1, p.w);
    enc.set_buffer(2, p.b);
  } else {
    enc.set_buffer(1, _padaln_patch);
    enc.set_buffer(2, _padaln_patch, nw * 4);
  }
  enc.set_buffer(3, _pcoords);
  enc.set_constant(4, D);
  enc.set_constant(5, n_t);
  enc.set_constant(6, first ? p.dtype : 0);
  enc.dispatch({(unsigned)D, (unsigned)n_t, 1}, {256, 1, 1});
  _flops.add(2ull * (std::uint64_t)D * R * (std::uint64_t)n_t);
}

namespace {

// silu(e) rounded to bf16, as the released forward hands it to the AdaLN
// (time_embed_), back in f32.
float
silu_bf16_(float e)
{
  const std::uint32_t u = (std::uint32_t)f32_to_bf16_(e / (1.0f + std::exp(-e)))
                          << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

// A in place, the n x n SPD system's Cholesky factor, then B (n x nrhs,
// row-major) solved in place. False when A is not positive definite.
bool
chol_solve_(std::vector<double>& A, int n, double* B, int nrhs)
{
  for (int j = 0; j < n; ++j) {
    double d = A[(std::size_t)j * n + j];
    for (int k = 0; k < j; ++k) {
      d -= A[(std::size_t)j * n + k] * A[(std::size_t)j * n + k];
    }
    if (!(d > 0.0)) { return false; }
    const double l = std::sqrt(d);
    A[(std::size_t)j * n + j] = l;
    for (int i = j + 1; i < n; ++i) {
      double v = A[(std::size_t)i * n + j];
      for (int k = 0; k < j; ++k) {
        v -= A[(std::size_t)i * n + k] * A[(std::size_t)j * n + k];
      }
      A[(std::size_t)i * n + j] = v / l;
    }
  }
  for (int c = 0; c < nrhs; ++c) {
    for (int i = 0; i < n; ++i) {        // L y = b
      double v = B[(std::size_t)i * nrhs + c];
      for (int k = 0; k < i; ++k) {
        v -= A[(std::size_t)i * n + k] * B[(std::size_t)k * nrhs + c];
      }
      B[(std::size_t)i * nrhs + c] = v / A[(std::size_t)i * n + i];
    }
    for (int i = n - 1; i >= 0; --i) {   // L^T x = y
      double v = B[(std::size_t)i * nrhs + c];
      for (int k = i + 1; k < n; ++k) {
        v -= A[(std::size_t)k * n + i] * B[(std::size_t)k * nrhs + c];
      }
      B[(std::size_t)i * nrhs + c] = v / A[(std::size_t)i * n + i];
    }
  }
  return true;
}

// The same system where it may be singular or nearly so: Cholesky when
// every pivot stays above 1e-12 of the largest diagonal (the solve as
// before, bit for bit), else the MINIMUM-NORM solution through A's
// eigenvectors (cyclic Jacobi), directions under 1e-12 of the largest
// eigenvalue dropped. An uncentred SVD table (EverWorld-Omni's 12-wide
// curve) needs it: its trailing columns carry almost nothing, and the
// curve's mean lies in its span as well as in the fit's constant column.
bool
spd_solve_(std::vector<double>& A, int n, double* B, int nrhs)
{
  double dmax = 0.0;
  for (int j = 0; j < n; ++j) {
    dmax = std::max(dmax, A[(std::size_t)j * n + j]);
  }
  if (!(dmax > 0.0)) { return false; }
  {
    std::vector<double> L = A;
    bool ok = true;
    for (int j = 0; j < n && ok; ++j) {
      double d = L[(std::size_t)j * n + j];
      for (int k = 0; k < j; ++k) {
        d -= L[(std::size_t)j * n + k] * L[(std::size_t)j * n + k];
      }
      ok = d > 1e-12 * dmax;
      if (!ok) { break; }
      const double l = std::sqrt(d);
      L[(std::size_t)j * n + j] = l;
      for (int i = j + 1; i < n; ++i) {
        double v = L[(std::size_t)i * n + j];
        for (int k = 0; k < j; ++k) {
          v -= L[(std::size_t)i * n + k] * L[(std::size_t)j * n + k];
        }
        L[(std::size_t)i * n + j] = v / l;
      }
    }
    if (ok) { return chol_solve_(A, n, B, nrhs); }
  }
  // A = Q diag(w) Q^T.
  std::vector<double> a = A, q((std::size_t)n * n, 0.0);
  for (int i = 0; i < n; ++i) { q[(std::size_t)i * n + i] = 1.0; }
  auto at = [&](int i, int j) -> double& { return a[(std::size_t)i * n + j]; };
  for (int sweep = 0; sweep < 100; ++sweep) {
    double off = 0.0;
    for (int i = 0; i < n; ++i) {
      for (int j = i + 1; j < n; ++j) { off += at(i, j) * at(i, j); }
    }
    if (off < 1e-30 * dmax * dmax) { break; }
    for (int p = 0; p < n; ++p) {
      for (int r = p + 1; r < n; ++r) {
        if (std::fabs(at(p, r)) < 1e-300) { continue; }
        const double th = (at(r, r) - at(p, p)) / (2.0 * at(p, r));
        const double t = (th >= 0 ? 1.0 : -1.0) /
                         (std::fabs(th) + std::sqrt(th * th + 1.0));
        const double c = 1.0 / std::sqrt(t * t + 1.0), sn = t * c;
        for (int k = 0; k < n; ++k) {
          const double akp = at(k, p), akr = at(k, r);
          at(k, p) = c * akp - sn * akr;
          at(k, r) = sn * akp + c * akr;
        }
        for (int k = 0; k < n; ++k) {
          const double apk = at(p, k), ark = at(r, k);
          at(p, k) = c * apk - sn * ark;
          at(r, k) = sn * apk + c * ark;
        }
        for (int k = 0; k < n; ++k) {
          double& vp = q[(std::size_t)k * n + p];
          double& vr = q[(std::size_t)k * n + r];
          const double kp = vp, kr = vr;
          vp = c * kp - sn * kr;
          vr = sn * kp + c * kr;
        }
      }
    }
  }
  double wmax = 0.0;
  for (int i = 0; i < n; ++i) { wmax = std::max(wmax, at(i, i)); }
  if (!(wmax > 0.0)) { return false; }
  std::vector<double> y((std::size_t)n);
  for (int c = 0; c < nrhs; ++c) {
    for (int k = 0; k < n; ++k) {       // y = diag(w)^+ Q^T b
      double v = 0.0;
      for (int i = 0; i < n; ++i) {
        v += q[(std::size_t)i * n + k] * B[(std::size_t)i * nrhs + c];
      }
      const double w = at(k, k);
      y[(std::size_t)k] = w > 1e-12 * wmax ? v / w : 0.0;
    }
    for (int i = 0; i < n; ++i) {       // x = Q y
      double v = 0.0;
      for (int k = 0; k < n; ++k) {
        v += q[(std::size_t)i * n + k] * y[(std::size_t)k];
      }
      B[(std::size_t)i * nrhs + c] = v;
    }
  }
  return true;
}

}  // namespace

// The pruned curve's basis in the RELEASED embedding. A pruned file kept
// only the AdaLN's response along the curve t -> silu(temb(t)), which the
// released MLP traces in an 8-dimensional affine span -- MEASURED on
// MiniMax-H3 FL2VA and Ref2VA: under 3e-9 of the curve's energy outside
// 8 dimensions, and a community pruned file's table spans either
// partition's curve to a relative residual of 1.5e-5 / 2.1e-5. So
// least squares over the table recovers U and m, and with them a
// full-model adapter's AdaLN delta B A silu(temb(t)) is (B A U) c(t) +
// B A m: an 8-wide weight delta and a bias delta, exact to that residual.
bool
MetalMiniMaxH3Transformer::ensure_curve_basis_(std::string* err)
{
  auto no = [&](std::string m) {
    if (err != nullptr) { *err = std::move(m); }
    return false;
  };
  if (!_basis.empty()) { return true; }
  if (!_cfg.pruned()) { return no("not a pruned DiT"); }
  if (_cfg.time_mlp_dir.empty()) {
    return no("no checkpoint with the released timestep MLP was named "
              "(Config::time_mlp_dir; generate-video names the graph's "
              "own partition)");
  }
  std::shared_ptr<WeightSet> ws = WeightSet::open(_cfg.time_mlp_dir, nullptr);
  if (!ws) { return no("cannot open '" + _cfg.time_mlp_dir + "'"); }
  const auto* in = ws->src().info("time_embedder.proj_in.weight");
  const auto* ou = ws->src().info("time_embedder.proj_out.weight");
  if (in == nullptr || ou == nullptr || in->shape.size() != 2 ||
      ou->shape.size() != 2 || ou->shape[1] != in->shape[0]) {
    return no("'" + _cfg.time_mlp_dir + "' carries no timestep MLP");
  }
  if (!to_host_f32_(*ws, _mc, "time_embedder.proj_in.weight", _time_in_w) ||
      !to_host_f32_(*ws, _mc, "time_embedder.proj_in.bias", _time_in_b) ||
      !to_host_f32_(*ws, _mc, "time_embedder.proj_out.weight",
                    _time_out_w) ||
      !to_host_f32_(*ws, _mc, "time_embedder.proj_out.bias", _time_out_b)) {
    return no("cannot read the timestep MLP of '" + _cfg.time_mlp_dir + "'");
  }
  _cfg.freq_dim = (int)in->shape[1];
  _cfg.time_hidden = (int)in->shape[0];
  const int M = (int)ou->shape[0];
  _basis.mlp = M;   // time_mlp_row_ reads the width through mlp_dim_()
  // S = silu(temb(t)) at every 4th knot (257 points: the curve is smooth
  // and its span 8-dimensional), the base MLP alone, in parallel.
  const int G = _cfg.curve_grid, step = 4;
  std::vector<int> knots;
  for (int g = 0; g < G; g += step) { knots.push_back(g); }
  if (knots.back() != G - 1) { knots.push_back(G - 1); }
  const int n = (int)knots.size();
  std::vector<float> S((std::size_t)n * M);
  {
    const int parts = 8;
    std::vector<std::future<void>> fs;
    for (int pi = 0; pi < parts; ++pi) {
      fs.push_back(std::async(std::launch::async, [&, pi]() {
        for (int i = pi; i < n; i += parts) {
          float* row = S.data() + (std::size_t)i * M;
          time_mlp_row_((double)knots[(std::size_t)i] / (double)(G - 1),
                        false, row, /*base_only=*/true);
          for (int j = 0; j < M; ++j) {
            row[j] = row[j] / (1.0f + std::exp(-row[j]));
          }
        }
      }));
    }
    for (auto& f : fs) { f.get(); }
  }
  // Least squares, S ~ [T | 1] X: the (R+1) x (R+1) normal matrix,
  // X [R+1, M]. The constant column carries the curve's mean, which
  // ComfyUI's centred table leaves out of T and an uncentred SVD
  // (EverWorld-Omni's) puts in it; the fit takes either.
  const int R = _cfg.time_dim, R1 = R + 1;
  std::vector<double> A((std::size_t)R1 * R1, 0.0),
      X((std::size_t)R1 * M, 0.0);
  for (int i = 0; i < n; ++i) {
    double ta[kMaxCurveDim + 1];
    for (int k = 0; k < R; ++k) {
      ta[k] = _adaln_t_table[(std::size_t)knots[(std::size_t)i] * R + k];
    }
    ta[R] = 1.0;
    for (int a = 0; a < R1; ++a) {
      for (int b = 0; b < R1; ++b) {
        A[(std::size_t)a * R1 + b] += ta[a] * ta[b];
      }
      const float* row = S.data() + (std::size_t)i * M;
      double* x = X.data() + (std::size_t)a * M;
      for (int j = 0; j < M; ++j) { x[j] += ta[a] * (double)row[j]; }
    }
  }
  if (!spd_solve_(A, R1, X.data(), M)) {
    _basis = CurveBasis{};
    return no("the curve table is degenerate");
  }
  double rr = 0.0, ss = 0.0;
  for (int i = 0; i < n; ++i) {
    const float* row = S.data() + (std::size_t)i * M;
    for (int j = 0; j < M; ++j) {
      double fit = X[(std::size_t)R * M + j];
      for (int k = 0; k < R; ++k) {
        fit += _adaln_t_table[(std::size_t)knots[(std::size_t)i] * R + k] *
               X[(std::size_t)k * M + j];
      }
      rr += (row[j] - fit) * (row[j] - fit);
      ss += (double)row[j] * row[j];
    }
  }
  const double residual = ss > 0.0 ? std::sqrt(rr / ss) : 1.0;
  if (residual > 1e-3) {
    _basis = CurveBasis{};
    return no(fmt("the timestep MLP of '{}' does not trace this file's "
                  "curve (relative residual {:.3g} over {} knots)",
                  _cfg.time_mlp_dir, residual, n)());
  }
  CurveBasis b;
  b.mlp = M;
  b.residual = residual;
  b.u.resize((std::size_t)M * R);
  b.m.resize((std::size_t)M);
  for (int j = 0; j < M; ++j) {
    for (int k = 0; k < R; ++k) {
      b.u[(std::size_t)j * R + k] = (float)X[(std::size_t)k * M + j];
    }
    b.m[(std::size_t)j] = (float)X[(std::size_t)R * M + j];
  }
  // pinv = (U^T U)^-1 U^T, [R, M].
  std::vector<double> G8((std::size_t)R * R, 0.0), Ut((std::size_t)R * M);
  for (int j = 0; j < M; ++j) {
    for (int a = 0; a < R; ++a) {
      Ut[(std::size_t)a * M + j] = X[(std::size_t)a * M + j];
      for (int c = 0; c < R; ++c) {
        G8[(std::size_t)a * R + c] +=
            X[(std::size_t)a * M + j] * X[(std::size_t)c * M + j];
      }
    }
  }
  if (!spd_solve_(G8, R, Ut.data(), M)) {
    _basis = CurveBasis{};
    return no("the curve's basis is degenerate");
  }
  b.pinv.assign(Ut.begin(), Ut.end());
  _basis = std::move(b);
  if (_mc->session() != nullptr) {
    _mc->session()->info(fmt(
        "MetalMiniMaxH3Transformer: the pruned curve's basis fit from the "
        "timestep MLP of '{}' ({} -> {} -> {}): relative residual {:.2g} "
        "over {} knots", _cfg.time_mlp_dir, _cfg.freq_dim, _cfg.time_hidden,
        M, residual, n));
  }
  return true;
}

// A PRUNED DiT under an adapter that moves its timestep embedding (one
// on the MLP, or a flow map's blend): the curve carries the embedding's
// projection c = pinv (s - m), s = silu(e), and the rest, (I - P)(s - m),
// is what the file's AdaLN cannot see -- MEASURED for HyperFlow's 8-step
// grid, 5-36% of the embedding and 6-49% of block 0's modulation. So the
// RELEASED AdaLN (Config::time_mlp_dir's blocks) projects that remainder
// once per schedule row, W (I - P)(s - m), into tables the projection
// adds (h3_adaln_pruned_res_f16): exact where the file's AdaLN is the
// released one pruned (W8 = W U, b8 = b + W m), and the released AdaLN's
// view of the remainder where the file merged another. One block's
// weight in memory at a time.
// PRUNE AT LOAD (Config::prune_adaln). The released AdaLN reads
// silu(temb(t)), a 2688-wide point that, over t in [0, 1], traces a curve
// whose energy past 8 principal dims is ~2e-9 -- which is what ComfyUI's
// pruned files store as `adaln_t_table`. So: sample the curve at 1025
// knots off THIS checkpoint's MLP (f32), take its mean m and its 8-dim
// principal subspace U (orthonormal; orthogonal iteration on the knots'
// Gram matrix), and fold every projection through it on the GPU:
// W' = W U, b' = W m + b, f32. A forward's coordinates are then exact,
// c(t) = U^T (s(t) - m) off the host MLP (time_embedding).
bool
MetalMiniMaxH3Transformer::prune_adaln_at_load_(WeightSet& ws,
                                                std::string* err)
{
  auto no = [&](std::string m) {
    if (err != nullptr) { *err = std::move(m); }
    return false;
  };
  const Config& c = _cfg;
  if (c.pruned()) { return no("the checkpoint is already pruned"); }
  // A RANK (a split training run's): the projections are read here,
  // whole -- the modulation is every rank's alike -- and folded, as an
  // unsplit model's are; its blocks hold none either way.
  const int M = c.time_dim, HT = c.time_hidden, FQ = c.freq_dim;
  if ((int)_time_in_w.size() != HT * FQ ||
      (int)_time_out_w.size() != M * HT) {
    return no("the timestep MLP is not loaded");
  }
  using PClock = std::chrono::steady_clock;
  const auto t0 = PClock::now();
  // ---- the curve, its mean and its principal subspace -----------------
  constexpr int G = 1025, R = 8;
  std::vector<double> S((std::size_t)G * M);
  {
    const int parts = 8;
    std::vector<std::future<void>> fs;
    for (int pi = 0; pi < parts; ++pi) {
      fs.push_back(std::async(std::launch::async, [&, pi]() {
        std::vector<float> row((std::size_t)M);
        for (int g = pi; g < G; g += parts) {
          time_mlp_row_((double)g / (double)(G - 1), false, row.data(),
                        /*base_only=*/true);
          double* d = S.data() + (std::size_t)g * M;
          for (int j = 0; j < M; ++j) {
            const float a = row[(std::size_t)j];
            d[j] = (double)(a / (1.0f + std::exp(-a)));
          }
        }
      }));
    }
    for (auto& f : fs) { f.get(); }
  }
  double ss = 0.0;
  for (double v : S) { ss += v * v; }
  std::vector<double> mean((std::size_t)M, 0.0);
  for (int g = 0; g < G; ++g) {
    const double* d = S.data() + (std::size_t)g * M;
    for (int j = 0; j < M; ++j) { mean[(std::size_t)j] += d[j]; }
  }
  for (double& v : mean) { v /= (double)G; }
  for (int g = 0; g < G; ++g) {
    double* d = S.data() + (std::size_t)g * M;
    for (int j = 0; j < M; ++j) { d[j] -= mean[(std::size_t)j]; }
  }
  // The knots' Gram matrix, and its leading 8-dim invariant subspace.
  std::vector<double> K((std::size_t)G * G);
  cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, G, G, M, 1.0,
              S.data(), M, S.data(), M, 0.0, K.data(), G);
  auto orthonormalize = [](std::vector<double>& V, int n, int k) {
    // Modified Gram-Schmidt over the k columns of a row-major [n, k],
    // twice for the last digits.
    for (int pass = 0; pass < 2; ++pass) {
      for (int a = 0; a < k; ++a) {
        for (int b = 0; b < a; ++b) {
          double dot = 0.0;
          for (int i = 0; i < n; ++i) {
            dot += V[(std::size_t)i * k + a] * V[(std::size_t)i * k + b];
          }
          for (int i = 0; i < n; ++i) {
            V[(std::size_t)i * k + a] -= dot * V[(std::size_t)i * k + b];
          }
        }
        double nn = 0.0;
        for (int i = 0; i < n; ++i) {
          nn += V[(std::size_t)i * k + a] * V[(std::size_t)i * k + a];
        }
        nn = std::sqrt(nn);
        if (!(nn > 0.0)) { return false; }
        for (int i = 0; i < n; ++i) { V[(std::size_t)i * k + a] /= nn; }
      }
    }
    return true;
  };
  std::vector<double> V((std::size_t)G * R), KV((std::size_t)G * R);
  for (int g = 0; g < G; ++g) {
    for (int a = 0; a < R; ++a) {
      V[(std::size_t)g * R + a] =
          std::cos(0.37 * (double)(g + 1) * (double)(a + 1)) +
          (a == 0 ? 1.0 : 0.0);
    }
  }
  if (!orthonormalize(V, G, R)) { return no("the curve is degenerate"); }
  for (int it = 0; it < 60; ++it) {
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, G, R, G, 1.0,
                K.data(), G, V.data(), R, 0.0, KV.data(), R);
    V.swap(KV);
    if (!orthonormalize(V, G, R)) { return no("the curve is degenerate"); }
  }
  // U = S^T V spans the curve's subspace of the embedding; orthonormal.
  std::vector<double> U((std::size_t)M * R);
  cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, M, R, G, 1.0,
              S.data(), M, V.data(), R, 0.0, U.data(), R);
  if (!orthonormalize(U, M, R)) { return no("the curve is degenerate"); }
  // Every knot's coordinates, and what the subspace leaves.
  std::vector<double> P((std::size_t)G * R);
  cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, G, R, M, 1.0,
              S.data(), M, U.data(), R, 0.0, P.data(), R);
  double rr = 0.0;
  for (int g = 0; g < G; ++g) {
    const double* d = S.data() + (std::size_t)g * M;
    for (int j = 0; j < M; ++j) {
      double fit = 0.0;
      for (int a = 0; a < R; ++a) {
        fit += P[(std::size_t)g * R + a] * U[(std::size_t)j * R + a];
      }
      rr += (d[j] - fit) * (d[j] - fit);
    }
  }
  const double residual = ss > 0.0 ? std::sqrt(rr / ss) : 1.0;
  if (residual > 1e-3) {
    return no(fmt("the timestep embedding's curve does not lie in 8 dims "
                  "(relative residual {:.3g})", residual)());
  }
  CurveBasis b;
  b.mlp = M;
  b.residual = residual;
  b.u.resize((std::size_t)M * R);
  b.m.resize((std::size_t)M);
  b.pinv.resize((std::size_t)R * M);
  for (int j = 0; j < M; ++j) {
    b.m[(std::size_t)j] = (float)mean[(std::size_t)j];
    for (int a = 0; a < R; ++a) {
      const double u = U[(std::size_t)j * R + a];
      b.u[(std::size_t)j * R + a] = (float)u;
      b.pinv[(std::size_t)a * M + j] = (float)u;
    }
  }
  std::vector<float> table((std::size_t)G * R);
  for (std::size_t i = 0; i < table.size(); ++i) { table[i] = (float)P[i]; }

  // ---- every projection onto it ----------------------------------------
  if (!_lib_regen.valid()) {
    _lib_regen = _mc->load_library("minimax_h3_regenerate_bf16");
  }
  const metal_compute::ComputeFunction fn_prune =
      _lib_regen.function("h3_adaln_prune_f32");
  _fn_pruned_mod = _lib_regen.function("h3_adaln_pruned_f16");
  _fn_pruned_patch = _lib_regen.function("h3_adaln_patch_f32");
  _fn_pruned_res = _lib_regen.function("h3_adaln_pruned_res_f16");
  if (!fn_prune.valid() || !_fn_pruned_mod.valid() ||
      !_fn_pruned_patch.valid() || !_fn_pruned_res.valid()) {
    return no("the pruned AdaLN kernels are missing from this build");
  }
  SharedBuffer ub = _mc->make_shared_buffer(b.u.size() * 4);
  SharedBuffer mb = _mc->make_shared_buffer(b.m.size() * 4);
  if (ub.empty() || mb.empty()) { return no("basis allocation"); }
  std::memcpy(ub.contents(), b.u.data(), b.u.size() * 4);
  std::memcpy(mb.contents(), b.m.data(), b.m.size() * 4);
  const bool had_deq = !_w_deq.empty();
  std::vector<PrunedAdaln> blocks((std::size_t)c.n_layers);
  PrunedAdaln fin;
  CommandStream cs = _mc->make_command_stream();
  std::size_t held = 0;
  for (int L = -1; L < c.n_layers; ++L) {
    const std::string nm = L < 0 ? std::string("final_layer.adaln_proj.linear")
                                 : blk_("blocks.", L, "adaln_proj.linear");
    const int D = L < 0 ? 2 * c.hidden : c.adaln_out();
    Linear l = linear_(ws, nm, true, Retain::Streamed);
    if (l.empty()) { return no("'" + nm + "' cannot be read"); }
    if (l.quantized || l.gc > 0) {
      return no("'" + nm + "' is quantized (a pack); only a dense or FP8 "
                "AdaLN is pruned at load");
    }
    PrunedAdaln p;
    p.dtype = 0;
    p.w = _mc->make_shared_buffer((std::size_t)D * R * 4);
    p.b = _mc->make_shared_buffer((std::size_t)D * 4);
    if (p.w.empty() || p.b.empty()) { return no("projection allocation"); }
    {
      ComputeEncoder enc = cs.begin_compute();
      Linear view;
      const Linear* d = fp8_dense_(enc, l, view, D, M);
      if (d == nullptr) { return no("'" + nm + "' cannot be widened"); }
      enc.set_function(fn_prune);
      enc.set_buffer(0, d->w);
      enc.set_buffer(1, l.b.empty() ? d->w : l.b);
      enc.set_buffer(2, ub);
      enc.set_buffer(3, mb);
      enc.set_buffer(4, p.w);
      enc.set_buffer(5, p.b);
      enc.set_constant(6, D);
      enc.set_constant(7, M);
      enc.set_constant(8, (int)(l.b.empty() ? 0 : 1));
      enc.dispatch({(unsigned)(256 * ((D + 7) / 8)), 1, 1}, {256, 1, 1});
    }
    std::string gerr;
    if (!cs.commit().wait_ok(&gerr)) { return no("the projection: " + gerr); }
    held += p.w.byte_size() + p.b.byte_size();
    (L < 0 ? fin : blocks[(std::size_t)L]) = std::move(p);
  }
  // The widening scratch an FP8 AdaLN grew is the AdaLN's, not a block's.
  if (!had_deq) { _w_deq = SharedBuffer{}; }
  _padaln = std::move(blocks);
  _final_padaln = std::move(fin);
  _final_adaln = Linear{};
  _adaln_t_table = std::move(table);
  _basis = std::move(b);
  _cfg.curve_grid = G;
  _cfg.time_dim = R;
  if (_cfg.time_mlp_dir.empty()) { _cfg.time_mlp_dir = ws.dir(); }
  _pruned_at_load = true;
  if (_mc->session() != nullptr) {
    _mc->session()->info(fmt(
        "MetalMiniMaxH3Transformer: AdaLN pruned at load -- {} projections "
        "onto the timestep embedding's 8-dim curve (relative residual "
        "{:.2g} over {} knots), {} MB held in place of the released "
        "[D, {}] projections, {:.1f} s",
        c.n_layers + 1, residual, G, held >> 20, M,
        std::chrono::duration<double>(PClock::now() - t0).count()));
  }
  return true;
}

bool
MetalMiniMaxH3Transformer::bake_pruned_off_curve_(
    const std::vector<float>& all, const std::vector<float>* all_r,
    std::string* err)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = "minimax-h3 bake_adaln (pruned): " + m; }
    _adaln_row0.clear();
    _adaln_nt.clear();
    _adaln_tab.clear();
    _final_adaln_tab = SharedBuffer{};
    return false;
  };
  const Config& c = _cfg;
  const int T = (int)all.size(), M = _basis.mlp;
  const int D = c.adaln_out(), FD = 2 * c.hidden;
  std::vector<float> e;
  if (!mlp_embedding_(all, all_r, &e)) {
    return fail("the released embedding could not be computed");
  }
  // The remainder rows, [T, M] bf16.
  SharedBuffer R = _mc->make_shared_buffer((std::size_t)T * M * 2);
  if (R.empty()) { return fail("allocation"); }
  auto* rp = static_cast<std::uint16_t*>(R.contents());
  double off = 0.0, tot = 0.0;
  std::vector<double> d((std::size_t)M);
  for (int t = 0; t < T; ++t) {
    const float* er = e.data() + (std::size_t)t * M;
    for (int j = 0; j < M; ++j) {
      d[(std::size_t)j] =
          (double)silu_bf16_(er[j]) - (double)_basis.m[(std::size_t)j];
    }
    double cc[kMaxCurveDim];
    const int R = c.time_dim;
    for (int k = 0; k < R; ++k) {
      const float* pk = _basis.pinv.data() + (std::size_t)k * M;
      double acc = 0.0;
      for (int j = 0; j < M; ++j) { acc += (double)pk[j] * d[(std::size_t)j]; }
      cc[k] = acc;
    }
    for (int j = 0; j < M; ++j) {
      double r = d[(std::size_t)j];
      for (int k = 0; k < R; ++k) {
        r -= (double)_basis.u[(std::size_t)j * R + k] * cc[k];
      }
      off += r * r;
      tot += d[(std::size_t)j] * d[(std::size_t)j];
      rp[(std::size_t)t * M + j] = f32_to_bf16_((float)r);
    }
  }
  std::shared_ptr<WeightSet> ws = WeightSet::open(_cfg.time_mlp_dir, nullptr);
  if (!ws) { return fail("cannot open '" + _cfg.time_mlp_dir + "'"); }
  // One projection's weight, as bf16, [n, M] -- unquantized only: this
  // reads it whole, and a packed one has no single format to read it in.
  auto weight = [&](const std::string& nm, int n) -> SharedBuffer {
    const auto* ti = ws->src().info(nm);
    if (ti == nullptr || ti->shape.size() != 2 || ti->shape[0] != n ||
        ti->shape[1] != M ||
        (ti->dtype != "BF16" && ti->dtype != "F16" && ti->dtype != "F32")) {
      return {};
    }
    return ti->dtype == "BF16"
               ? ws->read(nm, _mc, WeightSet::Residency::Copied)
               : to_bf16_(ws->src(), _mc, nm);
  };
  _adaln_tab.clear();
  _adaln_tab.resize((std::size_t)c.n_layers);
  CommandStream cs = _mc->make_command_stream();
  for (int L = -1; L < c.n_layers; ++L) {
    const std::string nm = L < 0 ? std::string("final_layer.adaln_proj."
                                               "linear.weight")
                                 : blk_("blocks.", c.src_layer(L),
                                        "adaln_proj.linear.weight");
    // The released DiT's block by the RELEASE's index: on Flash
    // (Config::flash) kept block L is its src_layer(L).
    const int n = L < 0 ? FD : D;
    Linear lw;
    lw.w = weight(nm, n);
    if (lw.w.empty()) {
      return fail(fmt("'{}' has no unquantized {} [{}, {}] (BF16 / F16 / "
                      "F32) to project the off-curve rows through",
                      _cfg.time_mlp_dir, nm, n, M)());
    }
    SharedBuffer tab = _mc->make_shared_buffer((std::size_t)T * n * 2);
    if (tab.empty()) { return fail("table allocation"); }
    {
      ComputeEncoder enc = cs.begin_compute();
      gemm_(enc, R, 0, lw, tab, 0, T, n, M);
    }
    _flops.flush(cs);
    if (!cs.commit().wait_ok(nullptr)) { return fail("the table GEMM"); }
    (L < 0 ? _final_adaln_tab : _adaln_tab[(std::size_t)L]) = std::move(tab);
  }
  if (_mc->session() != nullptr) {
    _mc->session()->info(fmt(
        "MetalMiniMaxH3Transformer: pruned AdaLN under an adapted timestep "
        "embedding -- {} rows, {:.1f}% of the silu'd embedding off the "
        "curve, projected through the released AdaLN of '{}' ({} MB of "
        "tables)", T, 100.0 * std::sqrt(off / std::max(tot, 1e-30)),
        _cfg.time_mlp_dir, adaln_table_bytes() >> 20));
  }
  return true;
}

bool
MetalMiniMaxH3Transformer::pruned_projects_() const
{
  if (!_cfg.pruned() || _basis.empty()) { return false; }
  if (two_time_active()) { return true; }
  for (const LoraSlot& sl : _lora) {
    if (sl.scale != 0.0f && (!sl.time_in.empty() || !sl.time_out.empty())) {
      return true;
    }
  }
  return false;
}

// A pruned adapter's AdaLN deltas (LoraSlot::pdelta): ComfyUI's `.diff`
// / `.diff_b` patches as the file stores them, then any full-model AdaLN
// module ported through the curve's basis -- both at strength 1, summed
// where a projection has both.
bool
MetalMiniMaxH3Transformer::bind_pruned_adaln_(lora::Adapter* ad,
                                              const std::string& path,
                                              bool diffusers, LoraSlot& slot,
                                              std::string* err)
{
  const Config& c = _cfg;
  const int D = c.adaln_out(), FD = 2 * c.hidden, R = c.time_dim;
  slot.pdelta.clear();
  slot.pdelta.resize((std::size_t)c.n_layers);
  slot.pdelta_final = SharedBuffer{};
  auto delta = [&](int L) -> float* {
    SharedBuffer& b = L < 0 ? slot.pdelta_final : slot.pdelta[(std::size_t)L];
    const std::size_t d = (std::size_t)(L < 0 ? FD : D);
    if (b.empty()) {
      b = _mc->make_shared_buffer(d * (std::size_t)(R + 1) * 4);
      if (b.empty()) { return nullptr; }
      std::memset(b.contents(), 0, d * (std::size_t)(R + 1) * 4);
    }
    return static_cast<float*>(b.contents());
  };
  int diffs = 0, ported = 0, skipped = 0;
  // ---- ComfyUI weight patches, `<layer>.diff` / `<layer>.diff_b` -----
  if (lora::Adapter::file_touches(path, "adaln_proj.linear.diff")) {
    std::shared_ptr<WeightSet> ws = WeightSet::open(path, nullptr);
    if (!ws) {
      if (err != nullptr) { *err = "minimax-h3 lora: cannot open " + path; }
      return false;
    }
    const std::string kW = ".adaln_proj.linear.diff";
    const std::string kB = ".adaln_proj.linear.diff_b";
    for (const std::string& nm : ws->src().tensor_names()) {
      auto ends = [&](const std::string& x) {
        return nm.size() > x.size() &&
               nm.compare(nm.size() - x.size(), x.size(), x) == 0;
      };
      const bool is_b = ends(kB), is_w = !is_b && ends(kW);
      if (!is_w && !is_b) { continue; }
      std::string k = nm.substr(0, nm.size() - (is_w ? kW : kB).size());
      for (const char* pre : {"model.diffusion_model.", "diffusion_model.",
                              "transformer."}) {
        const std::string ps(pre);
        if (k.compare(0, ps.size(), ps) == 0) { k = k.substr(ps.size()); }
      }
      int L = -2;
      if (k == "final_layer") {
        L = -1;
      } else if (k.compare(0, 7, "blocks.") == 0 &&
                 k.size() > 7 &&
                 k.find_first_not_of("0123456789", 7) == std::string::npos) {
        // The release's index, which on Flash (Config::flash) is not
        // the kept one: a patch on a dropped block is skipped.
        L = c.kept_layer(std::atoi(k.c_str() + 7));
        if (L < 0 || L >= c.n_layers) { L = -2; }
      }
      const auto* ti = ws->src().info(nm);
      const int d = L == -1 ? FD : D;
      const bool shape_ok =
          ti != nullptr &&
          (is_w ? (ti->shape.size() == 2 && ti->shape[0] == d &&
                   ti->shape[1] == R)
                : (ti->shape.size() == 1 && ti->shape[0] == d));
      std::vector<float> v;
      if (L == -2 || !shape_ok || !to_host_f32_(*ws, _mc, nm, v)) {
        ++skipped;
        continue;
      }
      float* dst = delta(L);
      if (dst == nullptr) { return false; }
      dst += is_w ? 0 : (std::size_t)d * R;
      for (std::size_t i = 0; i < v.size(); ++i) { dst[i] += v[i]; }
      ++diffs;
    }
  }
  // ---- a full-model adapter's AdaLN modules, ported ------------------
  // dW = B (A U), db = B (A m): the delta the module adds on the released
  // curve, B A silu(temb(t)), carried by the curve's coordinates.
  if (ad != nullptr) {
    std::string berr;
    bool basis = false, asked = false;
    for (int L = -1; L < c.n_layers; ++L) {
      const std::string mod =
          L < 0 ? (diffusers ? "norm_out.linear"
                             : "final_layer.adaln_proj.linear")
                : diffusers ? "transformer_blocks." +
                                  std::to_string(c.src_layer(L)) +
                                  ".adaln_proj.linear"
                            : blk_("blocks.", c.src_layer(L),
                                   "adaln_proj.linear");
      if (!ad->has(mod)) { continue; }
      if (!asked) {
        asked = true;
        basis = ensure_curve_basis_(&berr);
      }
      lora::HostFactors hf;
      const int d = L < 0 ? FD : D;
      if (!basis || !ad->bind_host(mod, d, _basis.mlp, &hf) || hf.empty()) {
        ++skipped;
        continue;
      }
      const int r = hf.rank, M = _basis.mlp;
      std::vector<double> au((std::size_t)r * R, 0.0), am((std::size_t)r, 0.0);
      for (int q = 0; q < r; ++q) {
        const float* a = hf.a.data() + (std::size_t)q * M;
        for (int j = 0; j < M; ++j) {
          const float* u = _basis.u.data() + (std::size_t)j * R;
          for (int k = 0; k < R; ++k) {
            au[(std::size_t)q * R + k] += a[j] * u[k];
          }
          am[(std::size_t)q] += (double)a[j] * _basis.m[(std::size_t)j];
        }
      }
      float* dst = delta(L);
      if (dst == nullptr) { return false; }
      for (int j = 0; j < d; ++j) {
        const float* bj = hf.b.data() + (std::size_t)j * r;
        double w[kMaxCurveDim] = {0}, bb = 0.0;
        for (int q = 0; q < r; ++q) {
          for (int k = 0; k < R; ++k) {
            w[k] += bj[q] * au[(std::size_t)q * R + k];
          }
          bb += bj[q] * am[(std::size_t)q];
        }
        for (int k = 0; k < R; ++k) {
          dst[(std::size_t)j * R + k] += (float)w[k];
        }
        dst[(std::size_t)d * R + j] += (float)bb;
      }
      ++ported;
    }
    if (asked && !basis && _mc->session() != nullptr) {
      _mc->session()->warn(fmt(
          "MetalMiniMaxH3Transformer: '{}' adapts the AdaLN of a full-model "
          "DiT, and this DiT is ComfyUI's pruned form; its AdaLN modules are "
          "skipped: {}", path, berr));
    }
  }
  slot.modules += diffs + ported;
  if ((diffs > 0 || ported > 0 || skipped > 0) && _mc->session() != nullptr) {
    _mc->session()->info(fmt(
        "MetalMiniMaxH3Transformer: '{}' on the pruned AdaLN: {} ComfyUI "
        "weight diff tensor(s), {} full-model module(s) ported onto the "
        "curve{}{}", path, diffs, ported,
        ported > 0 ? fmt(" (basis residual {:.2g})", _basis.residual)()
                   : std::string(),
        skipped > 0 ? fmt(", {} skipped", skipped)() : std::string()));
  }
  return true;
}

// WHOLE-TENSOR OVERWRITES. pi-H3 (Lakonik/pi-H3) is a LoRA plus the
// weights its distillation fine-tuned outright, both in the diffusers
// spelling, and the reference (LakonLab's load: every non-factor key
// assigned over the base state dict, then the LoRA fused at the
// adapter's strength) applies the second whole whatever the strength:
//
//   transformer_blocks.N.adaln_proj.linear.weight [D, 8] (.bias [D])
//                                         -> the pruned AdaLN, block N
//   transformer_blocks.N.attn.to_out.0.weight     -> attn.out_proj
//   transformer_blocks.N.ff.net.0.proj.weight     -> mlp.fc1, halves
//                                                    swapped
//   transformer_blocks.N.ff.net.2.weight          -> mlp.fc2
//   norm_out.linear.weight [2H, 8] (.bias)        -> final AdaLN
//   norm_out.norm.weight                          -> final_layer.norm
//   proj_out / audio_proj_out (.weight, .bias)    -> the two heads
//
// (ComfyUI-piFlow's key map, read as data, is the same.) The AdaLN's are
// [D, 8]: they read the pruned form's 8-dim point, so a released DiT --
// whose AdaLN reads the 2688-wide embedding -- cannot take them and the
// adapter is refused there. `dwd_*` is the pixel head (DWD): its
// pixel refiner is vae-decode's to run; `dwd_norm_out` is the DiT's,
// the modulation of the features it hands that head.
//
// THIS MODEL'S OWN NAMES too -- ComfyUI's, the pruned checkpoint's:
// DWD UltraFrame (Relic-Studios) ships its overwrites so, and ComfyUI's
// loader (its dwd_runtime/adapter_patch.py, read as data) keeps a name
// the checkpoint has as it is:
//
//   blocks.N.adaln_proj.linear.weight / .bias, blocks.N.attn.out_proj,
//   blocks.N.mlp.fc1 (the model's [gate; value] -- NOT swapped),
//   blocks.N.mlp.fc2, final_layer.adaln_proj.linear.*,
//   final_layer.norm.weight, final_layer.video_out / audio_out.*
//
// and a projection may be ComfyUI's int8 (`int8_tensorwise`, ConvRot or
// not: codes, a row's scale, a comfy_quant record), widened once to
// bf16 exactly as the base's own decode reads it -- ComfyUI's loader
// dequantizes such a layer before it patches. Its scale and record are
// bookkeeping, not tensors of their own. One file takes ONE spelling:
// `*diffusers` says which (bind_lora_ binds the factors by it).
bool
MetalMiniMaxH3Transformer::bind_sets_(const std::string& path,
                                      LoraSlot& slot, bool* took,
                                      bool* diffusers, std::string* err)
{
  *took = false;
  *diffusers = false;
  auto fail = [&](std::string m) {
    if (err != nullptr) { *err = "minimax-h3 lora: '" + path + "': " + m; }
    return false;
  };
  auto ends = [](const std::string& s, const std::string& x) {
    return s.size() >= x.size() &&
           s.compare(s.size() - x.size(), x.size(), x) == 0;
  };
  auto factor = [&](const std::string& nm) {
    return nm.find(".lora_") != std::string::npos ||
           nm.find(".curve_") != std::string::npos || ends(nm, ".alpha") ||
           ends(nm, ".diff") || ends(nm, ".diff_b");
  };
  // Header first: a file with no overwrite this reader knows is not one,
  // whatever else it holds -- the binders after this read the rest.
  auto wts = MetalLlamaWeights::open_model(path);
  if (!wts.has_value()) { return true; }
  const Config& c = _cfg;
  const int H = c.hidden, D = c.adaln_out(), FD = 2 * H;
  const int VPE = c.video_patch_elems(), AC = c.audio_channels;
  const int I = full_inner_(), F = full_ffn_();
  // Which overwrite a name is: its block (-1 top level) and its place.
  enum class Kind {
    kNone, kAdalnW, kAdalnB, kOut, kFc1, kFc2, kFinW, kFinB, kNorm,
    kVoutW, kVoutB, kAoutW, kAoutB, kDwdNormW, kDwdNormB, kDwd
  };
  // The spelling a name is in: 1 diffusers', 2 this model's own, 0 a
  // name either spells alike (dwd_*).
  auto kind_of = [&](const std::string& nm, int* L, int* sp) -> Kind {
    *L = -1;
    *sp = 0;
    if (nm.compare(0, 4, "dwd_") == 0) {
      if (nm == "dwd_norm_out.linear.weight") { return Kind::kDwdNormW; }
      if (nm == "dwd_norm_out.linear.bias") { return Kind::kDwdNormB; }
      return Kind::kDwd;
    }
    static const std::pair<const char*, Kind> kTop[] = {
        {"norm_out.linear.weight", Kind::kFinW},
        {"norm_out.linear.bias", Kind::kFinB},
        {"norm_out.norm.weight", Kind::kNorm},
        {"proj_out.weight", Kind::kVoutW},
        {"proj_out.bias", Kind::kVoutB},
        {"audio_proj_out.weight", Kind::kAoutW},
        {"audio_proj_out.bias", Kind::kAoutB}};
    static const std::pair<const char*, Kind> kTopOwn[] = {
        {"final_layer.adaln_proj.linear.weight", Kind::kFinW},
        {"final_layer.adaln_proj.linear.bias", Kind::kFinB},
        {"final_layer.norm.weight", Kind::kNorm},
        {"final_layer.video_out.weight", Kind::kVoutW},
        {"final_layer.video_out.bias", Kind::kVoutB},
        {"final_layer.audio_out.weight", Kind::kAoutW},
        {"final_layer.audio_out.bias", Kind::kAoutB}};
    for (const auto& [n, k] : kTop) {
      if (nm == n) { *sp = 1; return k; }
    }
    for (const auto& [n, k] : kTopOwn) {
      if (nm == n) { *sp = 2; return k; }
    }
    for (int own = 0; own < 2; ++own) {
      const std::string pre = own ? "blocks." : "transformer_blocks.";
      if (nm.compare(0, pre.size(), pre) != 0) { continue; }
      const std::size_t dot = nm.find('.', pre.size());
      if (dot == std::string::npos ||
          nm.find_first_not_of("0123456789", pre.size()) != dot ||
          dot == pre.size()) {
        return Kind::kNone;
      }
      *L = std::atoi(nm.c_str() + pre.size());
      *sp = own ? 2 : 1;
      const std::string rest = nm.substr(dot + 1);
      if (rest == "adaln_proj.linear.weight") { return Kind::kAdalnW; }
      if (rest == "adaln_proj.linear.bias") { return Kind::kAdalnB; }
      if (rest == (own ? "attn.out_proj.weight" : "attn.to_out.0.weight")) {
        return Kind::kOut;
      }
      if (rest == (own ? "mlp.fc1.weight" : "ff.net.0.proj.weight")) {
        return Kind::kFc1;
      }
      if (rest == (own ? "mlp.fc2.weight" : "ff.net.2.weight")) {
        return Kind::kFc2;
      }
      return Kind::kNone;
    }
    return Kind::kNone;
  };
  // The file's overwrites, and anything else of the model's it carries
  // whole -- which, beside them, is a weight the adapter needs that this
  // reader would drop: refused by name rather than run without.
  std::vector<std::pair<std::string, Kind>> sets;
  std::vector<int> layer;
  std::vector<std::string> unplaced;
  int spell = 0;   // 1 diffusers', 2 this model's; 3 both
  for (const std::string& nm : wts->tensor_names()) {
    if (factor(nm)) { continue; }
    int L = -1, sp = 0;
    const Kind k = kind_of(nm, &L, &sp);
    // An int8 layer's scale and comfy_quant record: its weight's own
    // bookkeeping, read with it (to_bf16_ -> fp8::decode_tensor_bf16).
    if (k == Kind::kNone && fp8::is_aux_name(nm)) { continue; }
    if (k == Kind::kNone) {
      unplaced.push_back(nm);
      continue;
    }
    spell |= sp;
    sets.emplace_back(nm, k);
    layer.push_back(L);
  }
  if (spell == 3) {
    return fail("its whole tensors mix the diffusers spelling "
                "(transformer_blocks.N.ff.net.0.proj, ...) with this "
                "model's own (blocks.N.mlp.fc1, ...); one file takes one");
  }
  *diffusers = spell == 1;
  // A pi-Flow adapter's whole tensors in a spelling neither of the two
  // above: bound as a LoRA alone it would run without the weights its
  // distillation replaced. Refused by name.
  if (sets.empty() && !unplaced.empty() &&
      wts->metadata().count("policy_config") > 0) {
    return fail(fmt("a pi-Flow adapter whose {} whole tensors are in no "
                    "spelling this reads (first: {}) -- the diffusers one "
                    "(transformer_blocks.N.ff.net.0.proj, norm_out, ...) or "
                    "this model's own (blocks.N.mlp.fc1, final_layer, ...)",
                    unplaced.size(), unplaced.front())());
  }
  if (sets.empty()) { return true; }
  if (!unplaced.empty()) {
    return fail(fmt("{} whole tensor{} beside its overwrites that this DiT "
                    "has no place for (first: {})", unplaced.size(),
                    unplaced.size() == 1 ? "" : "s", unplaced.front())());
  }
  // A RANK binds them at the checkpoint's widths, as its factors;
  // tp_cut_lora_ cuts the projections after (the AdaLN, norms and heads
  // are whole on every rank).
  bool adaln = false;
  for (const auto& [nm, k] : sets) {
    adaln = adaln || k == Kind::kAdalnW || k == Kind::kAdalnB ||
            k == Kind::kFinW || k == Kind::kFinB;
  }
  if (adaln && !c.pruned()) {
    return fail("it overwrites the AdaLN of ComfyUI's PRUNED form (an "
                "[adaln, 8] projection over the time curve's point) and this "
                "DiT is the released one; run it on a pruned DiT -- "
                "Comfy-Org's minimax_h3_fl2va_pruned_* (generate-video "
                "dit_dir)");
  }
  slot.set_ws = WeightSet::open(path, nullptr);
  if (!slot.set_ws) { return fail("cannot be opened"); }
  WeightSet& ws = *slot.set_ws;
  const MetalLlamaWeights& src = ws.src();
  auto shape_is = [&](const std::string& nm, std::vector<long> want) {
    const auto* ti = src.info(nm);
    if (ti == nullptr || ti->shape.size() != want.size()) { return false; }
    for (std::size_t i = 0; i < want.size(); ++i) {
      if (ti->shape[i] != want[i]) { return false; }
    }
    return true;
  };
  // A weight held as the adapter stores it, widened once to bf16 -- a
  // derived entry of the adapter's own set, which the slot keeps.
  auto held = [&](const std::string& nm) {
    return weight_(ws, nm, Retain::Cached);
  };
  // A block projection's overwrite stored as ComfyUI's int8 CONVROT (DWD
  // UltraFrame's blocks 46-49) on a token tier that runs such codes as
  // stored (i8_linear_'s rule, the base's own blocks): held AS those
  // codes and their row scales -- half the widened bf16 -- and run by the
  // route the base's blocks take, not the accurate tier's per-call
  // requantization of a bf16 copy. Empty where it is not one, or the DiT
  // runs another tier. A RANK holds its share of the codes, cut as
  // tp_linear_ cuts the base's own -- fc1's rows, the out projection's
  // and fc2's columns on the rotation's group edges, each row's scale
  // with its row -- read uncached; off a group's edge it keeps the bf16
  // (tp_cut_lora_ cuts it).
  fp8::Layout own_f8;
  bool own_f8_read = false;
  auto convrot_native = [&](const std::string& nm, int N, int K,
                            TpCut cut) -> Linear {
    const char* off = std::getenv("VPIPE_H3_CONVROT_NATIVE");
    if (!_i8_layout || !_i8 || *diffusers ||
        !_i8->convrot_available() ||
        (off != nullptr && std::atoi(off) == 0) || N < 16 ||
        N % 4 != 0 || K % 256 != 0 ||
        _i8->fast_group(K) != I8GemmContext::kTokenGroup) {
      return Linear{};
    }
    if (!own_f8_read) {
      own_f8_read = true;
      std::string ferr;
      if (!fp8::scan(src, &own_f8, &ferr, /*int8=*/true)) {
        own_f8 = fp8::Layout{};
      }
    }
    const fp8::Weight* fw = own_f8.find(nm);
    if (fw == nullptr || fw->format != fp8::Format::kI8 ||
        fw->rot_group != 256) {
      return Linear{};
    }
    Linear l;
    l.gc = I8GemmContext::kTokenGroup;
    l.n = N;
    l.k = K;
    l.cr = fw->rot_group;
    if (!c.tp.active()) {
      l.codes = ws.tensor(nm, _mc, WeightSet::Residency::Copied);
      l.cscales = convrot_row_scales_(src, *fw, N);
      if (l.codes.empty() || l.cscales.empty()) { return Linear{}; }
      return l;
    }
    const TpPart p = tp_part_(cut);
    if (p.N != N ||
        (p.k1 > 0 && (p.k0 % l.cr != 0 || p.k1 % l.cr != 0))) {
      return Linear{};
    }
    const SharedBuffer whole =
        ws.read(nm, _mc, WeightSet::Residency::Copied);
    const SharedBuffer rs = convrot_row_scales_(src, *fw, N);
    l.codes = tp_cut_(_mc, whole, N, p.rows, (std::size_t)p.k0,
                      (std::size_t)p.k1);
    l.cscales = tp_cut_(_mc, rs, N, p.rows, 0, 0);
    if (l.codes.empty() || l.cscales.empty()) { return Linear{}; }
    l.n = 0;
    for (const auto& [a, b] : p.rows) { l.n += b - a; }
    l.k = p.k1 > 0 ? p.k1 - p.k0 : K;
    return l;
  };
  slot.set_blocks.clear();
  slot.pset.clear();
  slot.pset_final = SharedBuffer{};
  slot.dwd_norm.clear();
  int n_sets = 0, dwd_head = 0;
  // An AdaLN overwrite as its difference from the trunk's own weight
  // (and bias), f32 [d * R + d]: pruned_mod_ adds it at 1. R the pruned
  // curve's width -- an overwrite of another width is refused by shape.
  const int RW = c.time_dim;
  auto pdiff = [&](int L) -> float* {
    SharedBuffer& b = L < 0 ? slot.pset_final : slot.pset[(std::size_t)L];
    const std::size_t d = (std::size_t)(L < 0 ? FD : D);
    if (b.empty()) {
      b = _mc->make_shared_buffer(d * (std::size_t)(RW + 1) * 4);
      if (b.empty()) { return nullptr; }
      std::memset(b.contents(), 0, d * (std::size_t)(RW + 1) * 4);
    }
    return static_cast<float*>(b.contents());
  };
  auto trunk_f32 = [](const SharedBuffer& b, int dtype, std::size_t i) {
    if (dtype == 0) { return static_cast<const float*>(b.contents())[i]; }
    if (dtype == 1) {
      return (float)static_cast<const _Float16*>(b.contents())[i];
    }
    return bf16_to_f32_(static_cast<const std::uint16_t*>(b.contents())[i]);
  };
  // A DiT that left blocks out (Config::flash): the file names the
  // RELEASE's blocks; each lands on its kept block, and one on a block
  // left out is skipped (said once below).
  int left_out = 0;
  for (std::size_t s = 0; s < sets.size(); ++s) {
    const std::string& nm = sets[s].first;
    const Kind k = sets[s].second;
    int L = layer[s];
    if (L >= 0 && !c.dropped_blocks.empty()) {
      L = c.kept_layer(L);
      if (L < 0) {
        ++left_out;
        continue;
      }
    }
    if (L >= c.n_layers) {
      return fail(fmt("{} names block {} of a {}-block DiT", nm, L,
                      c.n_layers)());
    }
    switch (k) {
      case Kind::kAdalnW: case Kind::kAdalnB:
      case Kind::kFinW: case Kind::kFinB: {
        const bool fin = k == Kind::kFinW || k == Kind::kFinB;
        const bool w = k == Kind::kAdalnW || k == Kind::kFinW;
        const int d = fin ? FD : D;
        if (!shape_is(nm, w ? std::vector<long>{d, RW}
                            : std::vector<long>{d})) {
          return fail(fmt("{} is not [{}{}]", nm, d,
                          w ? fmt(", {}", RW)() : std::string())());
        }
        const PrunedAdaln& p =
            fin ? _final_padaln : _padaln[(std::size_t)L];
        const SharedBuffer& base = w ? p.w : p.b;
        const std::size_t n = (std::size_t)d * (w ? RW : 1);
        if (base.empty() || base.byte_size() < n) {
          return fail(fmt("the DiT holds no pruned AdaLN for {}", nm)());
        }
        std::vector<float> v;
        if (!to_host_f32_(ws, _mc, nm, v) || v.size() != n) {
          return fail(fmt("{} cannot be read", nm)());
        }
        if (!fin && slot.pset.empty()) {
          slot.pset.resize((std::size_t)c.n_layers);
        }
        float* dst = pdiff(fin ? -1 : L);
        if (dst == nullptr) { return fail("out of memory"); }
        dst += w ? 0 : (std::size_t)d * RW;
        for (std::size_t i = 0; i < n; ++i) {
          dst[i] = v[i] - trunk_f32(base, p.dtype, i);
        }
        ++n_sets;
        break;
      }
      case Kind::kOut: case Kind::kFc1: case Kind::kFc2: {
        const std::vector<long> want =
            k == Kind::kOut ? std::vector<long>{H, I}
            : k == Kind::kFc1 ? std::vector<long>{2L * F, H}
                              : std::vector<long>{H, F};
        if (!shape_is(nm, want)) {
          return fail(fmt("{} is not [{}, {}]", nm, want[0], want[1])());
        }
        if (slot.set_blocks.empty()) {
          slot.set_blocks.resize((std::size_t)c.n_layers);
        }
        LoraSlot::SetBlock& sb = slot.set_blocks[(std::size_t)L];
        Linear& dst = k == Kind::kOut ? sb.out
                      : k == Kind::kFc1 ? sb.fc1 : sb.fc2;
        // A RANK keeps its cut alone, made as each overwrite is read: read
        // UNCACHED, or the slot's set would hold the whole tensor beside
        // the cut for the slot's life; and cut HERE, one tensor at a time,
        // or every overwrite would sit whole in bf16 until the bind ended
        // (2,058 MiB of DWD UltraFrame's twelve, a half share booking
        // 1,029).
        const bool rank = c.tp.active();
        const TpCut tc = k == Kind::kOut   ? TpCut::kOut
                         : k == Kind::kFc1 ? TpCut::kFc1
                                           : TpCut::kFc2;
        auto rank_cut = [&](const SharedBuffer& whole) -> SharedBuffer {
          if (whole.empty()) { return {}; }
          const TpPart p = tp_part_(tc);
          return tp_cut_(_mc, whole, p.N, p.rows, (std::size_t)p.k0 * 2,
                         (std::size_t)p.k1 * 2);
        };
        if (k == Kind::kFc1 && *diffusers) {
          // Diffusers' SwiGLU is [value; gate], fc1 here [gate; value]:
          // the halves swapped once, in the entry the slot keeps.
          const std::size_t half = (std::size_t)F * (std::size_t)H;
          MetalCompute* mc = _mc;
          auto swapped = [&src, mc, &nm, half]() -> SharedBuffer {
            SharedBuffer b = to_bf16_(src, mc, nm);
            if (b.empty() || b.byte_size() < half * 4) { return {}; }
            auto* p = static_cast<std::uint16_t*>(b.contents());
            std::swap_ranges(p, p + half, p + half);
            return b;
          };
          dst.w = rank ? rank_cut(swapped())
                       : ws.derived(std::string(kKey) + "set-fc1-swap/" + nm,
                                    swapped);
        } else if (Linear nat = convrot_native(nm, (int)want[0],
                                               (int)want[1], tc);
                   !nat.empty()) {
          dst = std::move(nat);
        } else {
          dst.w = rank ? rank_cut(to_bf16_(src, _mc, nm)) : held(nm);
        }
        if (dst.empty()) {
          return fail(fmt("{} cannot be read{}", nm,
                          rank ? " or cut for the rank" : "")());
        }
        ++n_sets;
        break;
      }
      case Kind::kNorm:
        if (!shape_is(nm, {H})) { return fail(nm + " is not [hidden]"); }
        slot.set_final_norm = held(nm);
        if (slot.set_final_norm.empty()) {
          return fail(fmt("{} cannot be read", nm)());
        }
        ++n_sets;
        break;
      case Kind::kVoutW: case Kind::kVoutB:
      case Kind::kAoutW: case Kind::kAoutB: {
        const bool vid = k == Kind::kVoutW || k == Kind::kVoutB;
        const bool w = k == Kind::kVoutW || k == Kind::kAoutW;
        const int n = vid ? VPE : AC;
        if (!vid && !c.audio) {
          return fail("it overwrites the audio head of an audio-less DiT");
        }
        if (!shape_is(nm, w ? std::vector<long>{n, H}
                            : std::vector<long>{n})) {
          return fail(fmt("{} is not [{}{}]", nm, n,
                          w ? ", hidden" : "")());
        }
        Linear& dst = vid ? slot.set_video_out : slot.set_audio_out;
        (w ? dst.w : dst.b) = held(nm);
        if ((w ? dst.w : dst.b).empty()) {
          return fail(fmt("{} cannot be read", nm)());
        }
        ++n_sets;
        break;
      }
      case Kind::kDwdNormW: case Kind::kDwdNormB: {
        const bool w = k == Kind::kDwdNormW;
        if (!shape_is(nm, w ? std::vector<long>{FD, RW}
                            : std::vector<long>{FD})) {
          return fail(fmt("{} is not [{}{}]", nm, FD,
                          w ? fmt(", {}", RW)() : std::string())());
        }
        std::vector<float> v;
        if (!to_host_f32_(ws, _mc, nm, v)) {
          return fail(fmt("{} cannot be read", nm)());
        }
        slot.dwd_norm.resize((std::size_t)FD * (RW + 1), 0.0f);
        std::copy(v.begin(), v.end(),
                  slot.dwd_norm.begin() + (w ? 0 : (std::ptrdiff_t)FD * RW));
        break;
      }
      case Kind::kDwd: ++dwd_head; break;
      case Kind::kNone: break;
    }
  }
  // A head overwritten in one half only keeps the checkpoint's other.
  for (Linear* l : {&slot.set_video_out, &slot.set_audio_out}) {
    if (l->w.empty() != l->b.empty()) {
      return fail("it overwrites half of an output head (its weight or its "
                  "bias alone)");
    }
  }
  slot.dwd = dwd_head > 0;
  if (slot.dwd && slot.dwd_norm.empty()) {
    return fail("its DWD head comes without dwd_norm_out, the modulation "
                "of the features it decodes");
  }
  slot.sets = n_sets;
  *took = n_sets > 0 || slot.dwd;
  if (*took && _mc->session() != nullptr) {
    std::string top;
    int blocks = 0, ada = 0, native = 0;
    for (const LoraSlot::SetBlock& sb : slot.set_blocks) {
      blocks += !sb.out.empty() || !sb.fc1.empty() || !sb.fc2.empty();
      native += (sb.out.cr > 0) + (sb.fc1.cr > 0) + (sb.fc2.cr > 0);
    }
    if (native > 0) {
      top += fmt(" ({} of their projections as the file's int8 ConvRot "
                 "codes, run as stored)", native)();
    }
    for (const SharedBuffer& b : slot.pset) { ada += !b.empty(); }
    if (!slot.pset_final.empty()) { top += ", the output AdaLN"; }
    if (!slot.set_final_norm.empty()) { top += ", the output norm"; }
    if (!slot.set_video_out.w.empty() || !slot.set_audio_out.w.empty()) {
      top += ", the heads";
    }
    _mc->session()->info(fmt(
        "MetalMiniMaxH3Transformer: '{}' overwrites {} tensors whole -- the "
        "pruned AdaLN of {} blocks, the projections of {}{} -- applied in "
        "full while its strength is not 0{}", path, n_sets, ada, blocks, top,
        slot.dwd ? fmt("; a DWD pixel head of {} tensors (vae-decode runs "
                       "it)", dwd_head)()
                 : std::string()));
  }
  if (left_out > 0 && _mc->session() != nullptr) {
    _mc->session()->warn(fmt(
        "MetalMiniMaxH3Transformer: '{}' overwrites {} tensor(s) of blocks "
        "this DiT left out; those are skipped", path, left_out));
  }
  return true;
}

// Read the adapter and bind its factors to the modules they name.
//
// The module names are the MODEL's own -- blocks.N.attn.qkv_proj,
// mlp.fc1/fc2, adaln_proj.linear, token_refiner.blocks.N.* -- so this is
// a lookup rather than a remap. That holds for kohya / musubi-tuner
// files too (`lora_unet_blocks_0_attn_qkv_proj.lora_down.weight`):
// musubi trains against these same module names and only flattens
// them, and lora::Adapter reads the flattening. A module the
// checkpoint does not carry is SKIPPED and counted, not an error: an
// adapter trained on a subset of the projections is normal, and
// refusing one would be refusing the common case.
bool
MetalMiniMaxH3Transformer::bind_lora_(const LoraSpec& spec, LoraSlot& slot,
                                      std::string* err)
{
  // Reading the FILE is shared with every other family that takes an
  // adapter (shared/runtime-lora.h): the publisher spellings, the
  // alpha/rank rescale, the bf16 conversion, the shape check and the
  // skip counting. What stays here is the MODULE LIST, which is the
  // model -- a family that shared that would bind an adapter to the
  // wrong projections and produce plausible wrong output.
  slot.scale = spec.scale;
  slot.path = spec.path;
  // The sampler a manifest beside the file states (SamplingContract),
  // whichever spelling its factors take. Read first, so a malformed one
  // refuses the adapter with its path before anything is bound.
  {
    std::string cerr;
    if (contract_of(spec.path, &slot.contract, &cerr)) {
      slot.has_contract = true;
    } else if (!cerr.empty()) {
      if (err != nullptr) { *err = "minimax-h3 lora: " + cerr; }
      return false;
    }
  }
  // Whole-tensor overwrites (pi-H3's, DWD UltraFrame's), beside
  // whatever factors follow -- in the spelling the overwrites took.
  bool set_took = false, set_diffusers = false;
  if (!bind_sets_(spec.path, slot, &set_took, &set_diffusers, err)) {
    return false;
  }
  if (set_took && !lora::Adapter::file_touches(spec.path, ".lora_")) {
    slot.blocks.resize((std::size_t)_cfg.n_layers);
    slot.refiner.resize((std::size_t)_cfg.n_refiner);
    slot.modules = slot.sets;
    return true;
  }
  // AdaLN curve branches first: a file of them alone (Open-H3-
  // Regenerate-2K's) is a slot with no LoRA factors at all.
  bool curved = false;
  if (!bind_curves_(spec.path, slot, &curved, err)) { return false; }
  // ComfyUI WEIGHT DIFFS on the AdaLN (`adaln_proj.linear.diff` /
  // `.diff_b`, added to the weight and the bias) are how the pruned
  // form's Turbo ports carry that half of the distillation, [D, 8] --
  // applied on a pruned DiT (bind_pruned_adaln_). On a released one they
  // fit nothing, and the rest of the adapter would run without them and
  // look like a weaker adapter: said, not skipped quietly.
  if (!_cfg.pruned() &&
      lora::Adapter::file_touches(spec.path, "adaln_proj.linear.diff") &&
      _mc->session() != nullptr) {
    _mc->session()->warn(fmt(
        "MetalMiniMaxH3Transformer: '{}' carries ComfyUI weight diffs on "
        "the AdaLN (adaln_proj.linear.diff / .diff_b) -- the pruned form's "
        "-- and this DiT is the released one, which does not apply them; "
        "its LoRA factors bind without them", spec.path));
  }
  if (curved && !lora::Adapter::file_touches(spec.path, ".lora_")) {
    // Curves alone: a slot with no factors, kept so the next adapter's
    // strength still lands on ITS slot (a slot is its index).
    slot.blocks.resize((std::size_t)_cfg.n_layers);
    slot.refiner.resize((std::size_t)_cfg.n_refiner);
    slot.modules = slot.curve.branches;
    return true;
  }
  // A DIAL (minimax-h3-dials.h) is not an adapter: one steering vector
  // on the prompt, no factors -- said by name, not as an adapter that
  // adapts nothing. ComfyUI's stock loader applies the condition_proj
  // spelling as a bias patch; here both spellings are `dials` rows.
  if (!lora::Adapter::file_touches(spec.path, ".lora_") &&
      (lora::Adapter::file_touches(spec.path, "token_refiner.dials_shift") ||
       lora::Adapter::file_touches(spec.path, "condition_proj.diff_b"))) {
    if (err != nullptr) {
      *err = "minimax-h3 lora: '" + spec.path + "' is a DIAL (one steering "
             "vector on the prompt), not a LoRA: give it to "
             "minimax-h3-model-config's `dials` as {\"dial\": file, "
             "\"strength\": s}";
    }
    return false;
  }
  std::string oerr;
  auto ad = lora::Adapter::open(spec.path, _mc, &oerr);
  if (!ad) {
    if (err != nullptr) { *err = "minimax-h3 lora: " + oerr; }
    return false;
  }

  // Every fused `attn.qkv_proj` the FILE supplied, so the check at the
  // end of this function can ask what kind of fusion they are.
  std::vector<LoraFactors*> fused_qkv;
  auto bind = [&](const std::string& mod, int N, int K, LoraFactors& out) {
    ad->bind(mod, N, K, &out);
  };

  const Config& c = _cfg;
  // A rank binds at the checkpoint's widths; tp_cut_lora_ cuts after.
  const int H = c.hidden, I = full_inner_(), F = full_ffn_();

  // ---- the DIFFUSERS decomposition ---------------------------------
  //
  // lightx2v publishes each Turbo adapter twice. The ComfyUI copy names
  // this model's own modules and binds below; the diffusers copy is the
  // ORIGINAL peft export and is a different DECOMPOSITION, not a
  // renaming:
  //
  //   transformer_blocks.N.            -> blocks.N.
  //   token_refiner.refiner_blocks.N.  -> token_refiner.blocks.N.
  //   attn.to_q + to_k + to_v          -> attn.qkv_proj  (FUSED)
  //   attn.to_out.0                    -> attn.out_proj
  //   ff.net.0.proj                    -> mlp.fc1  (B halves SWAPPED)
  //   ff.net.2                         -> mlp.fc2
  //
  // and its factors are spelled `.lora_A.default.weight` with ONE alpha
  // in `__metadata__` instead of a tensor per module.
  //
  // Every line of that was VERIFIED tensor-for-tensor against
  // upstream's own ComfyUI conversion of the same adapter, on a main
  // block and on a refiner block: A concatenates on the rank axis
  // exactly, B is exactly block-diagonal, fc1's halves are exactly
  // swapped, out_proj and fc2 are byte-identical, and alpha 8 over rank
  // 128 is the same strength as their fused 24 over 384. It is not
  // inferred from the metadata's description of itself.
  //
  // IT IS THE BETTER FILE TO HOLD, which is what makes this worth
  // doing rather than pointing users at the ComfyUI copy. A PUBLISHED
  // fusion is built for one qkv column grouping -- flat, in every case
  // that exists -- so it is silently wrong on the other publisher's
  // weights. Fusing it HERE builds the grouping this model actually
  // has, so the diffusers copy runs on both releases where the ComfyUI
  // copy runs on one. It is also the smaller download -- 1.38 GB
  // against 1.96, the difference being the two thirds of a
  // block-diagonal B that is zero -- and, bound BANDED below, the
  // smaller model too: the zeros are never built.
  // VDN-H3 wraps each DiT block's attention in a HybridAttention that
  // keeps the original module as `.orig`, so its adapters name
  // `attn.orig.to_q` where a plain diffusers export names `attn.to_q`.
  // The TOKEN REFINER is not wrapped -- only the DiT blocks are -- so
  // its targets keep the plain spelling and the prefix is per call
  // rather than per adapter. Same tensors either way: the branch shares
  // the backbone's projections, which is exactly why one adapter feeds
  // both halves of the hybrid.
  const bool vdn_hybrid = ad->has("transformer_blocks.0.attn.orig.to_q");
  // pi-H3 adapts the out projection and the feed-forward alone (no
  // q / k / v) and leaves its last four blocks to its overwrites, so it
  // is told by any of its modules on any block -- or by its overwrites'
  // spelling (DWD UltraFrame's are this model's own, and so are its
  // factors: `blocks.N.mlp.fc1` in the model's [gate; value] order).
  bool diffusers_names = vdn_hybrid || (set_took && set_diffusers);
  for (int i = 0; i < _cfg.n_layers && !diffusers_names; ++i) {
    const std::string b =
        "transformer_blocks." + std::to_string(_cfg.src_layer(i)) + ".";
    diffusers_names = ad->has(b + "attn.to_q") ||
                      ad->has(b + "attn.to_out.0") ||
                      ad->has(b + "ff.net.0.proj") ||
                      ad->has(b + "ff.net.2");
    if (i >= 3) { break; }
  }
  // The heads in diffusers' names (`proj_out`, an AnyFlow 2.0 file's
  // curvature heads) with no block module in either spelling: the
  // diffusers branch binds them. Beside this model's own block names
  // they would be one half of a file in two spellings: refused, not
  // half dropped.
  const bool d_heads = ad->has("proj_out") || ad->has("audio_proj_out") ||
                       ad->has("proj_out.basis_proj") ||
                       ad->has("audio_proj_out.basis_proj");
  if (d_heads && !diffusers_names) {
    bool own_blocks = false;
    for (int i = 0; i < _cfg.n_layers && !own_blocks && i < 4; ++i) {
      const std::string b = "blocks." + std::to_string(_cfg.src_layer(i)) +
                            ".";
      own_blocks = ad->has(b + "attn.qkv_proj") ||
                   ad->has(b + "attn.out_proj") ||
                   ad->has(b + "mlp.fc1") || ad->has(b + "mlp.fc2");
    }
    if (own_blocks) {
      if (err != nullptr) {
        *err = "minimax-h3 lora: '" + spec.path + "' names its blocks in "
               "this model's spelling (`blocks.N.attn.qkv_proj`) and its "
               "output heads in diffusers' (`proj_out`): one spelling a "
               "file";
      }
      return false;
    }
    diffusers_names = true;
  }
  // Overwrites in one spelling and factors in the other: one half would
  // bind and the other be dropped -- a model the distillation never saw.
  if (set_took) {
    bool own_factors = false;
    for (int i = 0; i < _cfg.n_layers && !own_factors && i < 4; ++i) {
      const std::string b =
          "blocks." + std::to_string(_cfg.src_layer(i)) + ".";
      own_factors = ad->has(b + "attn.out_proj") || ad->has(b + "mlp.fc1") ||
                    ad->has(b + "mlp.fc2") || ad->has(b + "attn.qkv_proj");
    }
    if (set_diffusers ? own_factors : diffusers_names) {
      if (err != nullptr) {
        *err = fmt("minimax-h3 lora: '{}': its whole tensors are in {} "
                   "spelling and its LoRA factors in {}; one file takes "
                   "one", spec.path,
                   set_diffusers ? "the diffusers" : "this model's own",
                   set_diffusers ? "this model's own" : "the diffusers")();
      }
      return false;
    }
  }
  // Flash with no `hyperflow` metadata naming what it left out: its
  // blocks are bound by the KEPT index, which past a dropped block is
  // not the release's an adapter was trained on.
  if (c.flash && c.dropped_blocks.empty() && _mc->session() != nullptr) {
    _mc->session()->warn(fmt(
        "MetalMiniMaxH3Transformer: this HyperFlow H3 Flash file states no "
        "dropped blocks (`hyperflow` metadata); an adapter on it is bound "
        "by the kept block's index"));
  }
  // A DiT that left blocks out (Config::flash): what an adapter trained
  // on the full model put on them has nowhere to go. Said, and run
  // without -- the rest of the adapter still binds by release index.
  if (!c.dropped_blocks.empty() && _mc->session() != nullptr) {
    std::string on;
    for (int d : c.dropped_blocks) {
      const std::string ds = std::to_string(d);
      bool any = false;
      for (const std::string& pre :
           {"transformer_blocks." + ds + ".", "blocks." + ds + "."}) {
        for (const char* m : {"attn.to_q", "attn.to_out.0", "ff.net.0.proj",
                              "ff.net.2", "adaln_proj.linear",
                              "attn.qkv_proj", "attn.out_proj", "mlp.fc1",
                              "mlp.fc2"}) {
          any = any || ad->has(pre + m);
        }
      }
      if (any) { on += (on.empty() ? "" : ", ") + ds; }
    }
    if (!on.empty()) {
      _mc->session()->warn(fmt(
          "MetalMiniMaxH3Transformer: '{}' adapts block(s) {} of the "
          "release, which this DiT left out; those modules are skipped",
          spec.path, on));
    }
  }
  if (diffusers_names) {
    const int HD = c.head_dim;
    const bool per_head = c.qkv_per_head;
    // Where part `pt` (0 = q, 1 = k, 2 = v) row `r` lands in the fused
    // [3 * inner] output. FLAT is [all q | all k | all v]; PER-HEAD
    // interleaves the three within each head, which is what every
    // MiniMaxAI release does and what no published fusion targets.
    const lora::Adapter::RowMap qkv_rows =
        [per_head, HD, I](int pt, int r) {
          return qkv_fused_row(pt, r, I, HD, per_head);
        };
    // Diffusers' SwiGLU is [value; gate] where fc1 here is read
    // [gate; value] -- see the fc1 half-order note in the forward.
    const lora::Adapter::RowMap swap_halves =
        [F](int, int r) { return r < F ? r + F : r - F; };
    // BANDED where it can be (see lora::Factors::banded): the three
    // adapters' B rows stored side by side with no zeros between them,
    // and each output tile contracting over its own part's rank. The
    // group is how many consecutive fused rows one of q/k/v owns -- a
    // head's worth per head, the whole inner width flat -- and every
    // second-factor kernel tiles at a width that divides both. The
    // block-diagonal bind stays as the fallback: the same arithmetic
    // with (parts-1)/parts of the second GEMM spent on zeros.
    const bool band = !_lora_band_off && _fn_gemm_acc_band.valid();
    const int qkv_group = per_head ? HD : I;
    int banded = 0;
    // out_proj and fc2 are byte-identical between the two copies, so
    // they take the plain bind and not a scatter that would copy every
    // row to its own index.
    auto bind_block = [&](const std::string& dp, const std::string& ap,
                          BlockLora& bl) {
      const std::vector<std::string> qkv = {dp + ap + "to_q",
                                            dp + ap + "to_k",
                                            dp + ap + "to_v"};
      if (band && ad->bind_banded(qkv, 3 * I, H, qkv_group, &bl.qkv,
                                  qkv_rows)) {
        ++banded;
      } else {
        ad->bind_fused(qkv, 3 * I, H, &bl.qkv, qkv_rows);
      }
      ad->bind(dp + ap + "to_out.0", H, I, &bl.out);
      ad->bind_fused({dp + "ff.net.0.proj"}, 2 * F, H, &bl.fc1, swap_halves);
      ad->bind(dp + "ff.net.2", H, F, &bl.fc2);
    };
    const std::string block_ap = vdn_hybrid ? "attn.orig." : "attn.";
    slot.blocks.resize((std::size_t)c.n_layers);
    // An adapter names the RELEASE's blocks: a DiT that left some out
    // (Config::flash) binds each kept block by its release index.
    for (int i = 0; i < c.n_layers; ++i) {
      bind_block("transformer_blocks." + std::to_string(c.src_layer(i)) +
                     ".",
                 block_ap, slot.blocks[(std::size_t)i]);
    }
    slot.refiner.resize((std::size_t)c.n_refiner);
    for (int i = 0; i < c.n_refiner; ++i) {
      bind_block("token_refiner.refiner_blocks." + std::to_string(i) + ".",
                 "attn.", slot.refiner[(std::size_t)i]);
    }
    // The AdaLN projections, which the plain diffusers and ComfyUI
    // exports do NOT adapt -- bind() simply finds nothing there, which
    // is why this costs those adapters nothing. VDN's turbo adapter is
    // the one that does: `transformer_blocks.N.adaln_proj.linear`
    // [96768, 2688] and `norm_out.linear` [10752, 2688], both at rank
    // 16 where everything else is 64. Left unbound they are the LARGEST
    // half of an 8-step distillation silently absent, and the model
    // still renders.
    //
    // SCALE: none of the three VDN adapters carries a `__metadata__`
    // alpha or a per-module `.alpha` tensor -- their alphas live only in
    // adapter_spec.json, which nothing here reads -- so every module
    // takes the mul = 1.0 fallback. That is EXACTLY right for these
    // files and by arithmetic rather than by design: alpha equals rank
    // throughout (64/64 for the two `default` adapters, and 64/64 plus
    // 16/16 for turbo's adaln group). An adapter of this shape whose
    // alpha differed from its rank would be applied at the wrong
    // strength with nothing to say so.
    for (int i = 0; i < c.n_layers; ++i) {
      ad->bind("transformer_blocks." + std::to_string(c.src_layer(i))
                   + ".adaln_proj.linear",
               c.adaln_out(), c.time_dim,
               &slot.blocks[(std::size_t)i].adaln);
    }
    ad->bind("norm_out.linear", 2 * H, c.time_dim, &slot.final_adaln);
    // The timestep MLP (diffusers' `time_embedder.linear_1/2`) and, for
    // a flow-map adapter, its endpoint twin -- on the CPU, in f32.
    if (!bind_flow_map_(*ad, spec.path, slot, err)) { return false; }
    // AnyFlow 2.0's curvature heads, the two output projections' own
    // (or a plain LoRA on them).
    if (!bind_basis_heads_(*ad, spec.path, slot, err)) { return false; }
    slot.modules  = ad->modules() + slot.curve.branches + slot.sets;
    slot.banded   = banded;
    // The heads' rank sizes the slot's scratch with the blocks': their
    // x A^T lands in the same region (lora_apply_rows_).
    slot.max_rank = std::max({ad->max_rank(), slot.basis_video.f.rank,
                              slot.basis_audio.f.rank, slot.head_video.rank,
                              slot.head_audio.rank});
    if (c.pruned() &&
        !bind_pruned_adaln_(ad.get(), spec.path, /*diffusers=*/true, slot,
                            err)) {
      return false;
    }
    if (slot.modules == 0) {
      if (err != nullptr) {
        *err = "minimax-h3 lora: '" + spec.path +
               "' looks like the diffusers decomposition but none of its "
               "modules fit this DiT";
      }
      return false;
    }
    if (_mc->session() != nullptr) {
      _mc->session()->info(fmt(
          "MetalMiniMaxH3Transformer: {} (diffusers decomposition, qkv "
          "fused HERE for this DiT's {} grouping, {} of {} banded; "
          "matrix-core band tiles {})",
          ad->summary(spec.path, slot.scale),
          per_head ? "PER-HEAD" : "flat", banded,
          c.n_layers + c.n_refiner,
          (_fn_lora_b128_band.valid() && _fn_lora_fused128_band.valid())
              ? "ready" : "absent"));
    }
    return true;
  }

  slot.blocks.resize((std::size_t)c.n_layers);
  for (int i = 0; i < c.n_layers; ++i) {
    BlockLora& bl = slot.blocks[(std::size_t)i];
    const std::string p = blk_("blocks.", c.src_layer(i), "");
    bind(p + "attn.qkv_proj", 3 * I, H, bl.qkv);
    if (!bl.qkv.empty()) { fused_qkv.push_back(&bl.qkv); }
    bind(p + "attn.out_proj", H, I, bl.out);
    bind(p + "mlp.fc1", 2 * F, H, bl.fc1);
    bind(p + "mlp.fc2", H, F, bl.fc2);
    // Not where the file's branch is a curve's (bind_curves_ took it).
    if ((std::size_t)i >= slot.curve.lora_layers.size() ||
        slot.curve.lora_layers[(std::size_t)i] == 0) {
      bind(p + "adaln_proj.linear", c.adaln_out(), c.time_dim, bl.adaln);
    }
  }
  slot.refiner.resize((std::size_t)c.n_refiner);
  for (int i = 0; i < c.n_refiner; ++i) {
    BlockLora& bl = slot.refiner[(std::size_t)i];
    const std::string p = blk_("token_refiner.blocks.", i, "");
    bind(p + "attn.qkv_proj", 3 * I, H, bl.qkv);
    if (!bl.qkv.empty()) { fused_qkv.push_back(&bl.qkv); }
    bind(p + "attn.out_proj", H, I, bl.out);
    bind(p + "mlp.fc1", 2 * F, H, bl.fc1);
    bind(p + "mlp.fc2", H, F, bl.fc2);
  }
  bind("final_layer.adaln_proj.linear", 2 * H, c.time_dim,
       slot.final_adaln);
  // Through the same door as the diffusers branch, so a flow-map adapter
  // in THIS spelling is bound whole or refused -- never bound as a plain
  // LoRA with its endpoint embedder silently left behind.
  if (!bind_flow_map_(*ad, spec.path, slot, err)) { return false; }
  // A plain LoRA on an output head, in this model's names.
  for (auto [name, f, n] :
       {std::tuple{"final_layer.video_out", &slot.head_video,
                   c.video_patch_elems()},
        std::tuple{"final_layer.audio_out", &slot.head_audio,
                   c.audio_channels}}) {
    if (!ad->has(name)) { continue; }
    if ((f == &slot.head_audio && !c.audio) || !ad->bind(name, n, H, f) ||
        f->banded()) {
      if (err != nullptr) {
        *err = fmt("minimax-h3 lora: '{}': {}'s LoRA is not [{}, rank] by "
                   "[rank, {}] on this DiT", spec.path, name, n, H)();
      }
      return false;
    }
    if (_mc->session() != nullptr) {
      _mc->session()->info(fmt(
          "MetalMiniMaxH3Transformer: '{}' carries a LoRA on {} -- applied "
          "after its GEMM (before AnyFlow 2.0's support, such factors "
          "were dropped)", spec.path, name));
    }
  }

  slot.modules  = ad->modules() + slot.curve.branches + slot.sets;
  slot.max_rank = std::max({ad->max_rank(), slot.head_video.rank,
                            slot.head_audio.rank});
  // PRUNED: the AdaLN's `.diff` patches and full-model modules, as f32
  // deltas on the trunk's projections (counted into `modules`).
  if (c.pruned() &&
      !bind_pruned_adaln_(ad.get(), spec.path, /*diffusers=*/false, slot,
                          err)) {
    return false;
  }
  // Curve branches alone, every one zero (bind_curves_ said so): bound
  // as a no-op, as the release's own curve file is.
  if (slot.modules == 0 && curved) { return true; }
  if (slot.modules == 0) {
    // NAME what would have matched. "none of this model's modules" is
    // the whole of what a user sees when a trainer's naming is one this
    // reader does not know, and it reads as a broken file -- so the
    // conventions it DOES know go in the message, with one module in
    // each spelling, which is what lets the next unknown one be
    // recognised as a naming question rather than a bad download.
    if (err != nullptr) {
      *err = "minimax-h3 lora: '" + spec.path +
             "' adapts none of this model's modules. Module names are "
             "read as this DiT's own (`blocks.0.attn.qkv_proj`, bare or "
             "under `diffusion_model.` / `transformer.`), as kohya / "
             "musubi-tuner's (`lora_unet_blocks_0_attn_qkv_proj`), or as "
             "the diffusers decomposition "
             "(`transformer_blocks.0.attn.to_q`); factors as lora_A / "
             "lora_B or lora_down / lora_up";
    }
    return false;
  }
  if (_mc->session() != nullptr) {
    _mc->session()->info(fmt(
        "MetalMiniMaxH3Transformer: {}",
        ad->summary(spec.path, slot.scale)));
  }
  // A FUSED qkv adapter carries a ROW ORDER, and it is adapted to this
  // DiT's rather than reported as a mismatch.
  //
  // `attn.qkv_proj` writes one [rows, 3*inner] block whose columns
  // Comfy-Org's repack groups FLAT ([all q | all k | all v]) and every
  // MiniMaxAI release groups PER HEAD ([q0 k0 v0 | q1 k1 v1 | ...]).
  // This tree re-orders neither publisher's weights -- it points the
  // attention at the right offsets -- so the delta has to be in the
  // base's order, and one built for the other publisher lands on the
  // wrong channels in all 50 blocks.
  //
  // THE MAP IS PROVEN, not derived: Comfy-Org's flat row r and
  // MiniMaxAI's per-head row qkv_fused_row(r/I, r%I, ..., true) are the
  // SAME WEIGHTS. MEASURED on the two published FL2VA checkpoints,
  // blocks.0.attn.qkv_proj: 156 sampled rows byte-identical under that
  // map, 3 of 156 under the identity (its fixed points).
  //
  // Only the fused projection is affected. out_proj, mlp.fc1/fc2 and
  // adaln_proj carry no grouping and were always applied correctly,
  // which is why a mismatch reads as "Turbo, but not quite" instead of
  // as a broken model -- and why it survived so long unnoticed.
  if (!fused_qkv.empty() && c.qkv_per_head &&
      spec.qkv_layout != LoraSpec::QkvLayout::kPerHead) {
    const int HD = c.head_dim;
    const lora::Adapter::RowMap to_per_head = [HD, I](int, int r) {
      return qkv_fused_row(r / I, r % I, I, HD, true);
    };
    int fixed = 0;
    for (LoraFactors* f : fused_qkv) {
      if (lora::Adapter::permute_b_rows(f, 3 * I, to_per_head)) { ++fixed; }
    }
    // MEASURED says the layout was read off the factors; ASSUMED says
    // it was taken on the evidence that every published adapter is
    // flat. Both permute; the log says which, because only one of them
    // is something the bytes could confirm.
    const bool measured =
        lora::Adapter::block_diagonal_b(*fused_qkv[0], 3, 3 * I);
    if (_mc->session() != nullptr) {
      _mc->session()->info(fmt(
          "MetalMiniMaxH3Transformer: '{}' adapts the FUSED attn.qkv_proj "
          "in the flat [q|k|v] order ({}) and this DiT groups qkv PER "
          "HEAD -- {} of {} blocks re-ordered to match. Set "
          "`lora_qkv_layout: per_head` if this adapter was trained on "
          "MiniMaxAI's weights", spec.path,
          measured ? "block-diagonal B, so read off the factors"
                   : "assumed: every published H3 adapter is",
          fixed, (int)fused_qkv.size()));
    }
  }
  return true;
}

// A RANK'S ADAPTER. Bound at the checkpoint's widths (bind_lora_ reads
// full_inner_ / full_ffn_), each block's four split projections' factors
// are cut as their weights were (tp_part_): a projection cut by its
// output ROWS -- q|k|v, fc1 -- keeps A whole and B's rows of the share,
// so its delta is the share's rows of the whole delta; one cut by its
// input COLUMNS -- the out projection, fc2 -- keeps B whole and A's
// columns of the share, so t = x_share A_share^T is this rank's part of
// x A^T, and the two ranks' deltas, summed with their partials, are the
// whole projection's. A BANDED q|k|v B (bind_banded) keeps its parts in
// the same row order: per head a head's q, k and v rows lie together,
// so the cut keeps the group; flat, each part's rows are the share's
// heads, and the group is the share's inner width. The AdaLN and the
// timestep MLP are whole on every rank, their factors as bound.
bool
MetalMiniMaxH3Transformer::tp_cut_factors_(LoraFactors& f, TpCut c,
                                            const std::string& where,
                                            std::string* err)
{
  if (f.empty()) { return true; }
  const TpPart p = tp_part_(c);
  if (p.k1 == 0) {
    // B [N, b_rank]: its rows.
    SharedBuffer b = tp_cut_(_mc, f.b, p.N, p.rows, 0, 0);
    if (b.empty()) {
      if (err != nullptr) { *err = where + ": its B could not be cut"; }
      return false;
    }
    f.b = std::move(b);
    if (c == TpCut::kQkv && f.banded() && !_cfg.qkv_per_head &&
        f.group == full_inner_()) {
      f.group = _cfg.tp.heads() * _cfg.head_dim;
    }
    return true;
  }
  // A [rank, K]: its columns.
  SharedBuffer a = tp_cut_(_mc, f.a, f.rank, {{0, f.rank}},
                           (std::size_t)p.k0 * 2, (std::size_t)p.k1 * 2);
  if (a.empty()) {
    if (err != nullptr) { *err = where + ": its A could not be cut"; }
    return false;
  }
  f.a = std::move(a);
  return true;
}

bool
MetalMiniMaxH3Transformer::tp_cut_lora_(LoraSlot& slot, std::string* err)
{
  auto cut = [&](LoraFactors& f, TpCut c, const std::string& where) {
    return tp_cut_factors_(f, c, "minimax-h3 lora: " + where, err);
  };
  auto blocks = [&](std::vector<BlockLora>& bs, const char* what) {
    for (std::size_t i = 0; i < bs.size(); ++i) {
      const std::string w = fmt("{} {}", what, i)();
      BlockLora& bl = bs[i];
      if (!cut(bl.qkv, TpCut::kQkv, w + " q|k|v") ||
          !cut(bl.out, TpCut::kOut, w + " out") ||
          !cut(bl.fc1, TpCut::kFc1, w + " fc1") ||
          !cut(bl.fc2, TpCut::kFc2, w + " fc2")) {
        return false;
      }
    }
    return true;
  };
  if (!blocks(slot.blocks, "block") || !blocks(slot.refiner, "refiner")) {
    return false;
  }
  // pi-H3's and DWD UltraFrame's whole-tensor overwrites of a block's
  // projections are cut as bind_sets_ reads them (the rank's rows of fc1,
  // its columns of the out projection and fc2), one at a time.
  return true;
}

std::vector<float>
MetalMiniMaxH3Transformer::lora_delta_for_test(
    int slot, int block, int which, const std::vector<float>& x) const
{
  if (slot < 0 || (std::size_t)slot >= _lora.size() || block < 0 ||
      (std::size_t)block >= _lora[(std::size_t)slot].blocks.size() ||
      which < 0 || which > 3) {
    return {};
  }
  const BlockLora& bl = _lora[(std::size_t)slot].blocks[(std::size_t)block];
  const LoraFactors& f = which == 0   ? bl.qkv
                         : which == 1 ? bl.out
                         : which == 2 ? bl.fc1
                                      : bl.fc2;
  if (f.empty()) { return {}; }
  const int r = f.rank;
  const std::size_t K = f.a.byte_size() / 2 / (std::size_t)r;
  if (x.size() != K) { return {}; }
  const int br = f.b_rank();
  const std::size_t N = f.b.byte_size() / 2 / (std::size_t)br;
  const auto* a = static_cast<const std::uint16_t*>(f.a.contents());
  const auto* b = static_cast<const std::uint16_t*>(f.b.contents());
  std::vector<double> t((std::size_t)r, 0.0);
  for (int i = 0; i < r; ++i) {
    for (std::size_t k = 0; k < K; ++k) {
      t[(std::size_t)i] += (double)bf16_to_f32_(a[(std::size_t)i * K + k]) *
                           x[k];
    }
  }
  std::vector<float> y(N, 0.0f);
  for (std::size_t c = 0; c < N; ++c) {
    // Banded: row c contracts over its part's window of t.
    const int t0 = f.banded()
                       ? (int)(((int)c / f.group) % f.parts) * br
                       : 0;
    double acc = 0.0;
    for (int j = 0; j < br; ++j) {
      acc += (double)bf16_to_f32_(b[c * (std::size_t)br + (std::size_t)j]) *
             t[(std::size_t)(t0 + j)];
    }
    y[c] = (float)acc;
  }
  return y;
}

bool
MetalMiniMaxH3Transformer::sampling_contract_of(const std::string& file,
                                                SamplingContract* out,
                                                std::string* err)
{
  namespace fs = std::filesystem;
  if (err != nullptr) { err->clear(); }
  std::error_code ec;
  const fs::path mp = fs::path(file).parent_path() / "manifest.json";
  if (!fs::is_regular_file(mp, ec)) { return false; }
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = "'" + mp.string() + "': " + m; }
    return false;
  };
  std::ifstream f(mp);
  std::stringstream ss;
  ss << f.rdbuf();
  const FlexData doc = FlexData::from_json(ss.str());
  if (!doc.is_object()) { return false; }   // someone else's manifest
  const auto o = doc.as_object();   // a view: `doc` owns it
  if (!o.contains("sampling")) { return false; }
  const FlexData smp = o.at("sampling");
  if (!smp.is_object()) { return fail("`sampling` is not an object"); }
  const auto so = smp.as_object();
  auto str = [](const FlexData& d) {
    return d.is_string() ? std::string(d.as_string("")) : std::string();
  };
  SamplingContract c;
  if (o.contains("release_id")) { c.release = str(o.at("release_id")); }
  if (o.contains("task")) { c.task = str(o.at("task")); }
  if (o.contains("trunk")) { c.trunk = str(o.at("trunk")); }
  if (so.contains("knots") && so.at("knots").is_array()) {
    const FlexData kn = so.at("knots");
    const auto ka = kn.as_array();
    for (std::size_t i = 0; i < ka.size(); ++i) {
      c.sigmas.push_back(ka[i].as_real(-1.0) / 1000.0);
    }
  }
  // diffusers' own check on a grid it is handed: strictly decreasing,
  // at most 1, ending at exactly 0.
  bool ok = c.sigmas.size() >= 2 && c.sigmas.front() <= 1.0 &&
            c.sigmas.back() == 0.0;
  for (std::size_t i = 1; ok && i < c.sigmas.size(); ++i) {
    ok = c.sigmas[i] < c.sigmas[i - 1];
  }
  if (!ok) {
    return fail("`sampling.knots` is not a grid strictly decreasing from "
                "at most 1000 to exactly 0");
  }
  auto num = [&](const char* k) {
    return so.contains(k) ? so.at(k).as_real(0.0) : 0.0;
  };
  c.video_shift = num("video_shift");
  c.audio_shift = num("audio_shift");
  const std::string method =
      so.contains("method") ? str(so.at("method")) : std::string();
  if (method == "renoise") {
    c.renoise = true;
  } else if (!method.empty() && method != "euler") {
    // A sampler this loop does not implement is refused BY NAME: run as
    // Euler it would be exactly the generic sampling the release warns
    // is not equivalent.
    return fail("`sampling.method` '" + method + "' is not one this "
                "sampler implements (renoise, euler)");
  }
  const std::string np =
      o.contains("numerics_policy") ? str(o.at("numerics_policy"))
                                    : std::string();
  if (np == "bf16_conditioning_v1") {
    c.bf16_conditioning = true;
  } else if (!np.empty() && np != "fp32_conditioning_v1") {
    return fail("`numerics_policy` '" + np + "' is not one this model "
                "implements (bf16_conditioning_v1, fp32_conditioning_v1)");
  }
  if (!c.trunk.empty() && contract_partition(c).empty()) {
    return fail("`trunk` '" + c.trunk + "' names no MiniMax-H3 DiT "
                "(transformer, transformer_ref)");
  }
  if (out != nullptr) { *out = std::move(c); }
  return true;
}

std::string
MetalMiniMaxH3Transformer::contract_partition(const SamplingContract& c)
{
  // The diffusers pipeline's two DiT folders: `transformer/` is FL2VA's,
  // `transformer_ref/` Ref2VA's (minimax-h3-diffusers-layout.h).
  if (c.trunk == "transformer") { return "fl2va"; }
  if (c.trunk == "transformer_ref") { return "ref2va"; }
  return {};
}

std::vector<float>
MetalMiniMaxH3Transformer::pi_flow_raw_grid(int steps,
                                            std::string_view release)
{
  // The release's own -- 1.0's README: MAX_RAW_T = {2: 0.93, 4: 0.96},
  // final_step_size_scale 0.6; 1.5's: max_raw_t 1.0 and
  // final_step_size_scale 0.5 at both counts; min_raw_t 0 --
  // FlowEulerODEScheduler's np.linspace(max, (max - min) fss / (N - 1 +
  // fss) + min, N, dtype=float32) -- numpy's in double (i * step + start,
  // the end set to `stop`), cast once -- and the terminal 0 the
  // scheduler appends.
  if (steps != 2 && steps != 4) { return {}; }
  const bool v15 = release == "1.5";
  const double m = v15 ? 1.0 : steps == 2 ? 0.93 : 0.96;
  const double fss = v15 ? 0.5 : 0.6;
  const double stop = (m - 0.0) * fss / ((double)(steps - 1) + fss) + 0.0;
  const double step = (stop - m) / (double)(steps - 1);
  std::vector<float> g;
  for (int i = 0; i < steps; ++i) {
    g.push_back((float)(i == steps - 1 ? stop : (double)i * step + m));
  }
  g.push_back(0.0f);
  return g;
}

MetalMiniMaxH3Transformer::PiFlowName
MetalMiniMaxH3Transformer::pi_flow_name_of(const std::string& file)
{
  PiFlowName out;
  // The step count: the last `<N>step` in the path (the release's folders
  // and files: pi_h3_2step_adapter/, pi_h3_4step_dwd_adapter_int8_...),
  // and where its digits start.
  std::size_t at = std::string::npos;
  for (std::size_t p = file.find("step"); p != std::string::npos;
       p = file.find("step", p + 1)) {
    std::size_t q = p;
    while (q > 0 && (file[q - 1] == '-' || file[q - 1] == '_')) { --q; }
    std::size_t d = q;
    while (d > 0 && std::isdigit((unsigned char)file[d - 1]) != 0) { --d; }
    if (d < q) {
      out.steps = std::atoi(file.c_str() + d);
      at = d;
    }
  }
  if (at == std::string::npos) { return out; }
  // The release: in the same name, a version token right before the
  // count -- separators between, nothing else -- itself a whole token
  // (at the name's start or after a separator, a `v` allowed).
  const std::size_t slash = file.rfind('/', at);
  const std::size_t from = slash == std::string::npos ? 0 : slash + 1;
  auto sep = [](char c) { return c == '_' || c == '-' || c == '.'; };
  auto digit = [](char c) { return std::isdigit((unsigned char)c) != 0; };
  std::size_t e = at;
  while (e > from && sep(file[e - 1])) { --e; }
  std::size_t b = e;
  while (b > from && digit(file[b - 1])) { --b; }
  if (b == e || b == from || !sep(file[b - 1])) { return out; }
  const std::size_t s = b - 1;
  std::size_t a = s;
  while (a > from && digit(file[a - 1])) { --a; }
  if (a == s) { return out; }
  std::size_t t = a;
  if (t > from && (file[t - 1] == 'v' || file[t - 1] == 'V')) { --t; }
  if (t != from && !sep(file[t - 1])) { return out; }
  const std::string release =
      file.substr(a, s - a) + "." + file.substr(b, e - b);
  if (release == "1.0" || release == "1.5") {
    out.release = release;
  } else {
    out.why = fmt("a pi-Flow adapter whose path names release {}, which "
                  "has no grid here (1.0 and 1.5 do); name its grid with "
                  "the model config's `sigmas`", release)();
  }
  return out;
}

namespace {

// A safetensors file's header (its tensors and `__metadata__`) and its
// size, or a null FlexData.
FlexData
safetensors_header_(const std::string& file, std::uint64_t* size = nullptr)
{
  std::ifstream f(file, std::ios::binary);
  if (!f) { return {}; }
  std::uint64_t n = 0;
  f.read(reinterpret_cast<char*>(&n), 8);
  if (!f || n == 0 || n > (std::uint64_t)64 << 20) { return {}; }
  std::string js((std::size_t)n, '\0');
  f.read(js.data(), (std::streamsize)n);
  if (!f) { return {}; }
  FlexData hdr = FlexData::from_json(js);
  if (!hdr.is_object()) { return {}; }
  if (size != nullptr) { *size = n; }
  return hdr;
}

// A safetensors file's `__metadata__` (strings), or a null FlexData.
FlexData
safetensors_metadata_(const std::string& file)
{
  const FlexData hdr = safetensors_header_(file);
  if (!hdr.is_object()) { return {}; }
  const auto o = hdr.as_object();
  if (!o.contains("__metadata__")) { return {}; }
  FlexData md = o.at("__metadata__");
  return md.is_object() ? md : FlexData{};
}

}  // namespace

bool
MetalMiniMaxH3Transformer::pi_flow_known_file(const std::string& file,
                                              int* steps,
                                              std::string* release)
{
  // The SHA-256 of `audio_proj_out.bias`'s 64 bytes in Lakonik/pi-H3's
  // eight released adapters (each pair: DWD and VAE-decoded alike).
  struct Known {
    const char* sha;
    int steps;
    const char* release;
  };
  static const Known kKnown[] = {
      {"fcd5dc960cdce1f6c56b961980c67d00eb73c2d04ff88f48678d291f35fc7ff7",
       2, "1.0"},
      {"1defbc3f65b0693e2b269c90728917db9b0c8a83fb18f5309075f4f9139c56c8",
       4, "1.0"},
      {"fb98b5833ac18dccc6333d323e8c134294505cfab11209c350c468118146185e",
       2, "1.5"},
      {"c3c2e98d96352f490aa01a4fce1e477ebc97b04e2e90213089573bd99563ad2a",
       4, "1.5"},
  };
  std::uint64_t n = 0;
  const FlexData hdr = safetensors_header_(file, &n);
  if (!hdr.is_object()) { return false; }
  const auto o = hdr.as_object();
  if (!o.contains("audio_proj_out.bias")) { return false; }
  const FlexData t = o.at("audio_proj_out.bias");
  if (!t.is_object()) { return false; }
  const auto to = t.as_object();   // a view: `t` owns it
  if (!to.contains("dtype") || !to.contains("data_offsets") ||
      to.at("dtype").as_string("") != "F16") {
    return false;
  }
  const FlexData off = to.at("data_offsets");
  if (!off.is_array() || off.as_array().size() != 2) { return false; }
  const std::int64_t lo = off.as_array()[0].as_int(-1);
  const std::int64_t hi = off.as_array()[1].as_int(-1);
  if (lo < 0 || hi - lo != 64) { return false; }
  std::ifstream f(file, std::ios::binary);
  unsigned char bytes[64];
  f.seekg((std::streamoff)(8 + n + (std::uint64_t)lo));
  f.read(reinterpret_cast<char*>(bytes), 64);
  if (!f) { return false; }
  unsigned char md[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256(bytes, 64, md);
  char hex[2 * CC_SHA256_DIGEST_LENGTH + 1];
  for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) {
    std::snprintf(hex + 2 * i, 3, "%02x", md[i]);
  }
  for (const Known& k : kKnown) {
    if (std::string_view(hex) == k.sha) {
      if (steps != nullptr) { *steps = k.steps; }
      if (release != nullptr) { *release = k.release; }
      return true;
    }
  }
  return false;
}

bool
MetalMiniMaxH3Transformer::pi_flow_contract_of(const std::string& file,
                                               SamplingContract* out,
                                               std::string* err)
{
  if (err != nullptr) { err->clear(); }
  const FlexData md = safetensors_metadata_(file);
  if (!md.is_object()) { return false; }
  const auto mo = md.as_object();
  if (!mo.contains("policy_config")) { return false; }
  const FlexData pc =
      FlexData::from_json(std::string(mo.at("policy_config").as_string("")));
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = "'" + file + "': " + m; }
    return false;
  };
  if (!pc.is_object()) { return fail("`policy_config` is not an object"); }
  // Both modalities' policies; DX on a grid is one evaluation a step,
  // the only one this loop runs (piflow.py: a DX policy with N = 1 is an
  // Euler step from the step's own velocity).
  const auto po = pc.as_object();
  for (const char* m : {"image", "audio"}) {
    if (!po.contains(m)) { continue; }
    const FlexData p = po.at(m);
    std::string type, mode;
    if (p.is_object()) {
      const auto pm = p.as_object();   // a view: `p` owns it
      if (pm.contains("type")) { type = pm.at("type").as_string(""); }
      if (pm.contains("mode")) { mode = pm.at("mode").as_string(""); }
    }
    if (type != "DX" || (!mode.empty() && mode != "grid")) {
      return fail(fmt("its {} policy is '{}' ({}); this sampler runs pi-Flow's "
                      "DX policy on a grid", m, type, mode)());
    }
  }
  // A released file by its weights, whatever its name; else its path.
  int steps = 0;
  std::string release;
  if (!pi_flow_known_file(file, &steps, &release)) {
    const PiFlowName name = pi_flow_name_of(file);
    if (name.steps == 0) {
      return fail("a pi-Flow adapter whose path names no step count (the "
                  "release's `pi_h3_<N>step_...`); name its grid with the "
                  "model config's `sigmas`");
    }
    if (!name.why.empty()) { return fail(name.why); }
    steps = name.steps;
    release = name.release;
  }
  const std::vector<float> g = pi_flow_raw_grid(steps, release);
  if (g.empty()) {
    return fail(fmt("a {}-step pi-Flow adapter; the release states grids for "
                    "2 and 4 steps", steps)());
  }
  SamplingContract c;
  c.release = fmt("pi-H3 {} {}-step", release, steps)();
  c.task = "fl2va";
  c.trunk = "transformer";
  for (float s : g) { c.sigmas.push_back((double)s); }
  c.video_shift = 12.0;
  c.audio_shift = 3.0;
  c.shift_f32 = true;
  if (out != nullptr) { *out = std::move(c); }
  return true;
}

bool
MetalMiniMaxH3Transformer::ultraframe_grid(std::string_view mode,
                                           std::vector<double>* raw,
                                           int* split)
{
#pragma clang fp contract(off)   // each op rounded, but the fma below
  // nodes.py MODE_PRESETS: steps, split_step, max_raw_t,
  // final_step_size_scale; min_raw_t 0 in all three.
  struct Mode {
    const char* name;
    int steps, split;
    double max_t, fss;
  };
  static const Mode kModes[] = {
      {"fast", 3, 2, 0.96, 0.45},
      {"cinema", 4, 3, 0.96, 0.70},
      {"draft", 2, 1, 0.93, 0.85},
  };
  const Mode* m = nullptr;
  for (const Mode& k : kModes) {
    if (mode == k.name) { m = &k; }
  }
  if (m == nullptr) { return false; }
  // _compute_piflow_sigmas: torch.linspace(max, (max - min) fss / (N - 1
  // + fss) + min, N) -- Python-double ends, the tensor float32: ATen
  // casts both ends, steps (end - start) / (N - 1) in float, and its
  // arm64 scalar kernel writes each node as ONE fused multiply-add, the
  // first half up from the start and the rest down from the end (the
  // rule moss_image's grid was MEASURED against torch on).
  const double stop_d = (m->max_t - 0.0) * m->fss /
                            ((double)(m->steps - 1) + m->fss) + 0.0;
  const float start = (float)m->max_t;
  const float stop = (float)stop_d;
  const int n = m->steps;
  const float step = (stop - start) / (float)(n - 1);
  const int halfway = n / 2;
  if (raw != nullptr) {
    raw->clear();
    for (int i = 0; i < n; ++i) {
      const float t = i < halfway
                          ? std::fma(step, (float)i, start)
                          : std::fma(-step, (float)(n - i - 1), stop);
      raw->push_back((double)t);
    }
    raw->push_back(0.0);
  }
  if (split != nullptr) { *split = m->split; }
  return true;
}

std::vector<double>
MetalMiniMaxH3Transformer::two_stage_sigmas(const SamplingContract& c,
                                            std::string_view mode,
                                            int stage, double video_shift,
                                            double refine_start)
{
#pragma clang fp contract(off)
  std::vector<double> raw = c.sigmas;
  int split = c.split;
  if (!mode.empty() && !ultraframe_grid(mode, &raw, &split)) { return {}; }
  if (split <= 0 || split + 1 >= (int)raw.size() ||
      (stage != 1 && stage != 2) || !(video_shift > 0.0)) {
    return {};
  }
  // ComfyUI's percent_to_sigma(1 - t) on the float32 node read back as
  // a Python float -- time_snr_shift(shift, t), shift t / (1 + (shift -
  // 1) t) in double -- then torch.tensor(..., float32). 1 - (1 - t) is
  // t exactly for every node here (each a float32 above 2^-30).
  std::vector<double> full;
  for (double t : raw) {
    if (t <= 0.0) {
      full.push_back(0.0);
      continue;
    }
    full.push_back(
        (double)(float)(video_shift * t / (1.0 + (video_shift - 1.0) * t)));
  }
  // ComfyUI's SplitSigmas(sigmas, split): [:split + 1] and [split:]. The
  // draft's last sigma is where its denoised output is read, so its last
  // step runs to 0 here: one step lands on that estimate.
  std::vector<double> out;
  if (stage == 1) {
    out.assign(full.begin(), full.begin() + split);
    out.push_back(0.0);
  } else {
    out.assign(full.begin() + split, full.end());
    if (refine_start > 0.0 && refine_start <= 1.0) {
      std::vector<double> from{refine_start};
      for (std::size_t i = 1; i < out.size(); ++i) {
        if (out[i] < refine_start) { from.push_back(out[i]); }
      }
      out = std::move(from);
    }
  }
  return out;
}

int
MetalMiniMaxH3Transformer::contract_clip_steps(const SamplingContract& c)
{
  if (c.split <= 0) { return std::max(0, (int)c.sigmas.size() - 1); }
  int most = 0;
  for (const char* m : {"fast", "cinema", "draft"}) {
    std::vector<double> raw;
    int split = 0;
    if (!ultraframe_grid(m, &raw, &split)) { continue; }
    const int steps = (int)raw.size() - 1;
    most = std::max({most, split, steps - split});
  }
  return most;
}

bool
MetalMiniMaxH3Transformer::ultraframe_contract_of(const std::string& file,
                                                  SamplingContract* out,
                                                  std::string* err)
{
  if (err != nullptr) { err->clear(); }
  const FlexData md = safetensors_metadata_(file);
  if (!md.is_object()) { return false; }
  const auto mo = md.as_object();
  if (!mo.contains("pih3_perfected")) { return false; }
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = "'" + file + "': " + m; }
    return false;
  };
  // Its pi-Flow policy, both modalities DX on a grid, as pi-H3's: one
  // evaluation a step, an Euler step.
  if (mo.contains("policy_config")) {
    const FlexData pc = FlexData::from_json(
        std::string(mo.at("policy_config").as_string("")));
    if (!pc.is_object()) {
      return fail("`policy_config` is not an object");
    }
    const auto po = pc.as_object();
    for (const char* m : {"image", "audio"}) {
      if (!po.contains(m)) { continue; }
      const FlexData p = po.at(m);
      std::string type, mode;
      if (p.is_object()) {
        const auto pm = p.as_object();   // a view: `p` owns it
        if (pm.contains("type")) { type = pm.at("type").as_string(""); }
        if (pm.contains("mode")) { mode = pm.at("mode").as_string(""); }
      }
      if (type != "DX" || (!mode.empty() && mode != "grid")) {
        return fail(fmt("its {} policy is '{}' ({}); this sampler runs "
                        "pi-Flow's DX policy on a grid", m, type, mode)());
      }
    }
  }
  SamplingContract c;
  c.release = "DWD UltraFrame";
  c.task = "ref2va";
  c.trunk = "transformer_ref";
  if (!ultraframe_grid("fast", &c.sigmas, &c.split)) {
    return fail("no grid");
  }
  c.video_shift = 12.0;
  c.audio_shift = 6.0;
  c.shift_f32 = false;
  if (out != nullptr) { *out = std::move(c); }
  return true;
}

bool
MetalMiniMaxH3Transformer::contract_of(const std::string& file,
                                       SamplingContract* out,
                                       std::string* err)
{
  std::string why;
  // A manifest beside the file first (Pika H3 Flex); then DWD
  // UltraFrame's header, before pi-H3's: its header carries a pi-Flow
  // policy too, and no step count in its name.
  if (sampling_contract_of(file, out, &why)) { return true; }
  if (why.empty() && ultraframe_contract_of(file, out, &why)) {
    return true;
  }
  if (why.empty() && pi_flow_contract_of(file, out, &why)) { return true; }
  if (why.empty() && anyflow2_contract_of(file, out, &why)) { return true; }
  if (err != nullptr) { *err = why; }
  return false;
}

// ---- AnyFlow 2.0 ------------------------------------------------------
//
// NVlabs/AnyFlow's AnyFlow 2.0 adapters for H3 T2VA and Ref2VA: a peft
// LoRA (rank 256, alpha 256) on every block's attention and feed-forward
// and the token refiner's, saved as a torch file `{"ema": state_dict}`,
// and two CURVATURE HEADS (Anyflow2CurvatureHead) in place of the output
// projections -- see basis_heads(). Their sampler is plain Euler on a
// grid of the release's (H3FlowMapDiscreteScheduler), which the
// release's `inference.yml` beside the file states.

namespace {

// The few keys of a release's inference.yml, by their dotted path
// (`models.scheduler_cfg.shift`). Block mappings of scalars alone --
// what the release writes; a flow list (`[4]`) is kept as its text.
std::map<std::string, std::string>
read_yaml_scalars(const std::string& path)
{
  std::map<std::string, std::string> out;
  std::ifstream in(path);
  if (!in) { return out; }
  std::vector<std::pair<int, std::string>> stack;   // indent, key
  std::string line;
  auto trim = [](std::string v) {
    const auto a = v.find_first_not_of(" \t\r");
    if (a == std::string::npos) { return std::string(); }
    const auto b = v.find_last_not_of(" \t\r");
    return v.substr(a, b - a + 1);
  };
  while (std::getline(in, line)) {
    // A comment: '#' at a line's start or after a space.
    for (std::size_t i = 0; i < line.size(); ++i) {
      if (line[i] == '#' && (i == 0 || line[i - 1] == ' ')) {
        line.resize(i);
        break;
      }
    }
    if (trim(line).empty()) { continue; }
    const int indent = (int)line.find_first_not_of(' ');
    const auto colon = line.find(':', (std::size_t)indent);
    if (colon == std::string::npos) { continue; }
    const std::string key =
        trim(line.substr((std::size_t)indent, colon - (std::size_t)indent));
    const std::string val = trim(line.substr(colon + 1));
    while (!stack.empty() && stack.back().first >= indent) {
      stack.pop_back();
    }
    std::string full;
    for (const auto& [ind, k] : stack) { full += k + "."; }
    full += key;
    if (val.empty()) {
      stack.emplace_back(indent, key);
    } else {
      out[full] = val;
    }
  }
  return out;
}

bool
yaml_number(const std::map<std::string, std::string>& y,
            const std::string& key, double* v)
{
  const auto it = y.find(key);
  if (it == y.end()) { return false; }
  std::string t = it->second;
  // `[4]`: a flow list's first entry.
  if (!t.empty() && t.front() == '[') {
    t = t.substr(1, t.find_first_of(",]") - 1);
  }
  try {
    std::size_t used = 0;
    *v = std::stod(t, &used);
    return used > 0;
  } catch (...) {
    return false;
  }
}

}  // namespace

// Read once a file as it is: every contract_of falls through to it, and
// lora_footprint and the binder ask again. Keyed by the path and the
// file's and its inference.yml's modification times (or absence).
bool
MetalMiniMaxH3Transformer::anyflow2_of(const std::string& file,
                                       AnyFlow2* out, std::string* err)
{
  struct Read {
    std::string key;
    bool ok = false;
    AnyFlow2 a;
    std::string err;
  };
  static std::mutex mu;
  static std::map<std::string, Read> cache;
  namespace fs = std::filesystem;
  auto stamp = [](const fs::path& f) {
    std::error_code ec;
    const auto t = fs::last_write_time(f, ec);
    return ec ? std::string("-")
              : std::to_string((long long)t.time_since_epoch().count());
  };
  const std::string key =
      stamp(file) + "|" +
      stamp(fs::path(file).parent_path() / "inference.yml");
  {
    std::lock_guard<std::mutex> lk(mu);
    const auto it = cache.find(file);
    if (it != cache.end() && it->second.key == key) {
      if (err != nullptr) { *err = it->second.err; }
      if (it->second.ok && out != nullptr) { *out = it->second.a; }
      return it->second.ok;
    }
  }
  Read r;
  r.key = key;
  r.ok = anyflow2_read_(file, &r.a, &r.err);
  if (err != nullptr) { *err = r.err; }
  if (r.ok && out != nullptr) { *out = r.a; }
  std::lock_guard<std::mutex> lk(mu);
  cache[file] = std::move(r);
  return cache[file].ok;
}

bool
MetalMiniMaxH3Transformer::anyflow2_read_(const std::string& file,
                                          AnyFlow2* out, std::string* err)
{
  if (err != nullptr) { err->clear(); }
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = "'" + file + "': " + m; }
    return false;
  };
  // Told by its heads' factors, whatever else it holds -- or, ONE head
  // for every basis (a plain `proj_out` LoRA, which the reference's
  // expand_singlehead_lora repeats), by the inference.yml beside it
  // stating its bases: a plain head LoRA alone says nothing.
  bool heads = false, single = false;
  {
    const auto w = MetalLlamaWeights::open(file);
    if (!w.has_value()) { return false; }
    for (const std::string& t : w->tensor_names()) {
      if (t.find("proj_out.basis_proj.lora_") != std::string::npos) {
        heads = true;
        break;
      }
      for (const char* pre : {"", "diffusion_model.", "transformer.",
                              "base_model.model.",
                              "ema.base_model.model."}) {
        const std::string m = std::string(pre) + "proj_out.lora_";
        single = single || t.compare(0, m.size(), m) == 0;
      }
    }
    if (!heads && !single) { return false; }
  }
  AnyFlow2 a;
  a.single_head = !heads;
  const std::filesystem::path yml =
      std::filesystem::path(file).parent_path() / "inference.yml";
  std::error_code ec;
  if (!heads && !std::filesystem::is_regular_file(yml, ec)) {
    return false;
  }
  if (std::filesystem::is_regular_file(yml, ec)) {
    const auto y = read_yaml_scalars(yml.string());
    const std::string tc = "models.transformer_cfg.";
    const std::string bc = tc + "continuous_basis_cfg.";
    if (!heads) {
      bool bases = false;
      for (const auto& [k, v] : y) {
        bases = bases || k.compare(0, bc.size(), bc) == 0;
      }
      if (!bases) { return false; }
    }
    if (const auto it = y.find(tc + "subfolder"); it != y.end()) {
      a.trunk = it->second;
    }
    if (a.trunk != "transformer" && a.trunk != "transformer_ref") {
      return fail(fmt("its inference.yml names the trunk '{}'; H3's are "
                      "`transformer` and `transformer_ref`", a.trunk)());
    }
    double v = 0.0;
    if (yaml_number(y, bc + "num_horizon_basis", &v)) { a.basis = (int)v; }
    if (yaml_number(y, bc + "video_shift", &v)) { a.head_video_shift = v; }
    if (yaml_number(y, bc + "audio_shift", &v)) { a.head_audio_shift = v; }
    if (yaml_number(y, tc + "lora_config.lora_rank", &v)) {
      a.lora_rank = (int)v;
    }
    if (yaml_number(y, tc + "lora_config.lora_alpha", &v)) {
      a.lora_alpha = (int)v;
    }
    if (yaml_number(y, "models.scheduler_cfg.shift", &v)) {
      a.video_shift = v;
    }
    if (yaml_number(y, "models.audio_scheduler_cfg.shift", &v)) {
      a.audio_shift = v;
    }
    double fv = 1.0, fa = 1.0;
    const bool hv = yaml_number(
        y, "models.scheduler_cfg.final_step_size_scale", &fv);
    const bool ha = yaml_number(
        y, "models.audio_scheduler_cfg.final_step_size_scale", &fa);
    if (hv && ha && fv != fa) {
      return fail(fmt("its inference.yml scales the video's final step by "
                      "{} and the audio's by {}; one grid runs both", fv,
                      fa)());
    }
    a.final_step_size_scale = hv ? fv : ha ? fa : 1.0;
    if (yaml_number(y, "val.sample_cfg.num_inference_steps", &v)) {
      a.steps = (int)v;
    }
  } else {
    // A file alone: the release's own facts by its path's names.
    const std::string p = file;
    std::string lower(p.size(), ' ');
    std::transform(p.begin(), p.end(), lower.begin(),
                   [](unsigned char ch) { return (char)std::tolower(ch); });
    const std::string base =
        std::filesystem::path(lower).filename().string();
    if (lower.find("ref2va") != std::string::npos) {
      a.trunk = "transformer_ref";
      a.final_step_size_scale = 0.6;
    } else if (lower.find("t2va") != std::string::npos) {
      a.final_step_size_scale = 0.5;
    } else {
      return fail("an AnyFlow 2.0 adapter with no inference.yml beside it, "
                  "and a name that says neither H3-T2VA nor H3-Ref2VA");
    }
    const auto st = base.rfind("step");
    std::size_t d = st;
    while (st != std::string::npos && d > 0 &&
           std::isdigit((unsigned char)base[d - 1])) {
      --d;
    }
    if (st != std::string::npos && d < st) {
      a.steps = std::atoi(base.substr(d, st - d).c_str());
    }
  }
  if (a.steps < 1) {
    return fail("an AnyFlow 2.0 adapter that states no step count (its "
                "inference.yml's `num_inference_steps`, or `<N>step` in "
                "its name)");
  }
  if (a.basis < 1 || a.head_video_shift <= 0.0 || a.head_audio_shift <= 0.0 ||
      a.video_shift <= 0.0 || a.audio_shift <= 0.0 ||
      !(a.final_step_size_scale > 0.0) ||
      !std::isfinite(a.final_step_size_scale)) {
      return fail("its inference.yml states a basis count, a shift or a "
                  "final step scale that is not positive");
  }
  if (out != nullptr) { *out = std::move(a); }
  return true;
}

bool
MetalMiniMaxH3Transformer::anyflow2_contract_of(const std::string& file,
                                                SamplingContract* out,
                                                std::string* err)
{
  AnyFlow2 a;
  if (!anyflow2_of(file, &a, err)) { return false; }
  SamplingContract c;
  c.release = fmt("AnyFlow 2.0 {}-step", a.steps)();
  c.trunk = a.trunk;
  c.task = a.trunk == "transformer_ref" ? "ref2va" : "fl2va";
  // get_raw_timesteps: linspace(1, 0, N + 1) in float64, the first N
  // replaced by 1 - i / (N - 1 + scale), all cast to float32.
  const int N = a.steps;
  const double f = a.final_step_size_scale;
  for (int i = 0; i < N; ++i) {
    const double t = f != 1.0 ? 1.0 - (double)i / ((double)(N - 1) + f)
                              : 1.0 - (double)i / (double)N;
    c.sigmas.push_back((double)(float)t);
  }
  c.sigmas.push_back(0.0);
  c.video_shift = a.video_shift;
  c.audio_shift = a.audio_shift;
  c.shift_f32 = true;
  c.anyflow2 = true;
  if (out != nullptr) { *out = std::move(c); }
  return true;
}

std::vector<double>
MetalMiniMaxH3Transformer::basis_weights(double t, double r, int basis,
                                         double shift)
{
  std::vector<double> w((std::size_t)std::max(basis, 0), 0.0);
  if (basis <= 0) { return w; }
  const double k = shift - 1.0;
  // H3 time is 1 - sigma(raw); the bases lie in 1 - raw.
  auto raw = [&](double mt) { return (1.0 - mt) / (1.0 + k * mt); };
  const double start = std::clamp(1.0 - raw(t), 0.0, 1.0);
  const double end = std::clamp(1.0 - raw(r), 0.0, 1.0);
  const double spacing = basis > 1 ? 1.0 / (double)(basis - 1) : 1.0;
  auto center = [&](int i) { return (double)i * spacing; };
  auto point = [&](double v) {
    if (basis == 1) {
      w[0] = 1.0;
      return;
    }
    for (int i = 0; i < basis; ++i) {
      w[(std::size_t)i] = std::max(
          0.0, 1.0 - std::fabs(v - center(i)) * (double)(basis - 1));
    }
  };
  const double interval = end - start;
  if (basis == 1 || interval < 1e-6) {
    point(start);
    return w;
  }
  // The exact weighted mean of a linear piece against d(time)/du over
  // [left, right]; its series where beta is small.
  auto segment = [&](double left, double right, double slope,
                     double at_left) {
    const double length = std::max(0.0, right - left);
    const double z_left = 1.0 + k * (1.0 - left);
    const double z_right = z_left - k * length;
    const double mass = shift * length / (z_left * z_right);
    const double beta = k * length / z_left;
    double frac;
    if (std::fabs(beta) < 1e-3) {
      frac = 0.5 + beta / 6.0 + beta * beta / 12.0 +
             beta * beta * beta / 20.0;
    } else {
      frac = (beta + (1.0 - beta) * std::log1p(-beta)) / (beta * beta);
    }
    return mass * (at_left + slope * length * frac);
  };
  const double z_start = 1.0 + k * (1.0 - start);
  const double z_end = 1.0 + k * (1.0 - end);
  const double delta = shift * interval / (z_start * z_end);
  const double safe = delta == 0.0 ? 1.0 : delta;
  for (int i = 0; i < basis; ++i) {
    const double c = center(i);
    double left = std::max(start, c - spacing);
    double right = std::min(end, c);
    const double rising =
        segment(left, right, 1.0 / spacing, 1.0 + (left - c) / spacing);
    left = std::max(start, c);
    right = std::min(end, c + spacing);
    const double falling =
        segment(left, right, -1.0 / spacing, 1.0 - (left - c) / spacing);
    w[(std::size_t)i] = (rising + falling) / safe;
  }
  return w;
}

std::string
MetalMiniMaxH3Transformer::basis_interval_refused(double t, double r,
                                                  double shift)
{
  const double k = shift - 1.0;
  auto raw = [&](double mt) { return (1.0 - mt) / (1.0 + k * mt); };
  const double start = 1.0 - raw(t), end = 1.0 - raw(r);
  // The reference's own (_coefficients: 1e-5; its 1e-6 is the empty
  // interval's test, basis_weights').
  constexpr double eps = 1e-5;
  if (!std::isfinite(start) || !std::isfinite(end) || start < -eps ||
      start > 1.0 + eps || end < -eps || end > 1.0 + eps) {
    return fmt("the interval ({}, {}) lies outside [0, 1] in the bases' "
               "time", t, r)();
  }
  if (start > end + eps) {
    return fmt("the interval ({}, {}) runs backwards: a step that ends "
               "noisier than it starts", t, r)();
  }
  return {};
}

std::string
MetalMiniMaxH3Transformer::basis_base_replaced_(int out_head) const
{
  bool live = false;
  for (const LoraSlot& sl : _lora) {
    if (sl.scale != 0.0f && !sl.basis_video.b.empty()) { live = true; }
  }
  if (!live) { return {}; }
  // The copies repeat the checkpoint's head WEIGHT: a fold over another
  // (a per-step head, another adapter's head overwrite) is not the
  // trained head. The rest refused here are few-step distillations of
  // their own -- pi-H3's output AdaLN and norm, DWD's pixel head -- which
  // do not compose with AnyFlow 2.0's, and are refused as that. What
  // only ADDS (another slot's block or head LoRA, a final AdaLN LoRA, a
  // ControlNet's hints) runs beside the heads.
  if (out_head >= 0) {
    return "a per-step output head (set_step_heads) replaces the head "
           "the curvature heads repeat";
  }
  for (const LoraSlot& sl : _lora) {
    if (sl.scale == 0.0f) { continue; }
    if (!sl.set_video_out.w.empty() || !sl.set_audio_out.w.empty()) {
      return "another adapter replaces an output head the curvature heads "
             "repeat";
    }
    if (!sl.set_final_norm.empty() || !sl.pset_final.empty()) {
      return "another adapter replaces the output AdaLN or norm the heads "
             "read";
    }
    if (sl.dwd) {
      return "a DWD adapter makes the frames by its pixel head";
    }
  }
  return {};
}

bool
MetalMiniMaxH3Transformer::anyflow2_live() const
{
  const SamplingContract* c = sampling_contract();
  return basis_heads() || (c != nullptr && c->anyflow2);
}

bool
MetalMiniMaxH3Transformer::basis_heads() const
{
  for (const LoraSlot& sl : _lora) {
    if (sl.scale != 0.0f && !sl.basis_video.b.empty()) { return true; }
  }
  return false;
}

bool
MetalMiniMaxH3Transformer::set_basis_steps(const std::vector<float>& vt,
                                           const std::vector<float>& vr,
                                           const std::vector<float>& at,
                                           const std::vector<float>& ar,
                                           std::string* err)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = "AnyFlow 2.0 heads: " + m; }
    return false;
  };
  if (vr.size() != vt.size() || at.size() != vt.size() ||
      ar.size() != vt.size()) {
    return fail("the two modalities' timesteps and endpoints differ in "
                "count");
  }
  if (const std::string why = basis_base_replaced_(-1); !why.empty()) {
    return fail(why);
  }
  for (LoraSlot& sl : _lora) {
    for (LoraSlot::BasisHead* h : {&sl.basis_video, &sl.basis_audio}) {
      if (h->b.empty()) { continue; }
      const bool vid = h == &sl.basis_video;
      const std::vector<float>& T = vid ? vt : at;
      const std::vector<float>& R = vid ? vr : ar;
      const int rank = h->f.rank, N = h->n;
      const std::size_t blk = (std::size_t)N * (std::size_t)rank;
      h->step.clear();
      h->step.resize(T.size());
      std::vector<float> mix(blk);
      for (std::size_t i = 0; i < T.size(); ++i) {
        if (const std::string why = basis_interval_refused(
                (double)T[i], (double)R[i], h->shift);
            !why.empty()) {
          return fail(fmt("step {}'s {} head: {}", i,
                          vid ? "video" : "audio", why)());
        }
        const std::vector<double> w =
            basis_weights((double)T[i], (double)R[i], h->basis, h->shift);
        std::fill(mix.begin(), mix.end(), 0.0f);
        for (int b = 0; b < h->basis; ++b) {
          const float wb = (float)w[(std::size_t)b];
          if (wb == 0.0f) { continue; }
          const float* src = h->b.data() + (std::size_t)b * blk;
          for (std::size_t j = 0; j < blk; ++j) { mix[j] += wb * src[j]; }
        }
        LoraFactors& f = h->step[i];
        f.rank = rank;
        f.a = h->f.a.subview(0, h->f.a.byte_size());
        f.b = _mc->make_shared_buffer(blk * 2);
        if (f.b.empty()) { return fail("a step's head cannot be allocated"); }
        auto* d = static_cast<std::uint16_t*>(f.b.contents());
        for (std::size_t j = 0; j < blk; ++j) { d[j] = f32_to_bf16_(mix[j]); }
      }
    }
  }
  return true;
}

bool
MetalMiniMaxH3Transformer::bind_basis_heads_(lora::Adapter& ad,
                                             const std::string& path,
                                             LoraSlot& slot,
                                             std::string* err)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = "minimax-h3 lora: '" + path + "': " + m; }
    return false;
  };
  const Config& c = _cfg;
  // A PLAIN LoRA on a head -- an AnyFlow 2.0 file with one head for
  // every basis, or any adapter that trains the heads: one pair, on
  // every forward.
  const int VPE = c.video_patch_elems();
  for (auto [name, f, n] :
       {std::tuple{"proj_out", &slot.head_video, VPE},
        std::tuple{"audio_proj_out", &slot.head_audio, c.audio_channels}}) {
    if (!ad.has(name)) { continue; }
    if (f == &slot.head_audio && !c.audio) {
      return fail("a LoRA on the audio head, on a DiT with no audio "
                  "branch");
    }
    if (!ad.bind(name, n, c.hidden, f) || f->banded()) {
      return fail(fmt("{}'s LoRA is not [{}, rank] by [rank, {}]", name, n,
                      c.hidden)());
    }
  }
  if ((!slot.head_video.empty() || !slot.head_audio.empty()) &&
      _mc->session() != nullptr) {
    _mc->session()->info(fmt(
        "MetalMiniMaxH3Transformer: '{}' carries a LoRA on the output "
        "head{} -- applied after its GEMM (before AnyFlow 2.0's support, "
        "such factors were dropped)", path,
        !slot.head_video.empty() && !slot.head_audio.empty() ? "s" : ""));
  }
  const bool hv = ad.has("proj_out.basis_proj");
  const bool ha = ad.has("audio_proj_out.basis_proj");
  if (!hv && !ha) { return true; }
  if (!slot.head_video.empty() || !slot.head_audio.empty()) {
    return fail("an adapter with both a plain LoRA and curvature heads on "
                "its output heads");
  }
  if (!hv || (c.audio && !ha)) {
    return fail("an AnyFlow 2.0 adapter with one curvature head and not "
                "the other");
  }
  if (ha && !c.audio) {
    return fail("an AnyFlow 2.0 adapter with an audio head, on a DiT with "
                "no audio branch");
  }
  if (c.pruned() || c.flash) {
    return fail("an AnyFlow 2.0 adapter, trained on the released DiT; this "
                "one is pruned");
  }
  AnyFlow2 a;
  std::string why;
  if (!anyflow2_of(path, &a, &why)) {
    return fail(why.empty() ? "its curvature heads cannot be read" : why);
  }
  if (a.lora_rank > 0 && a.lora_alpha > 0 && a.lora_rank != a.lora_alpha) {
    return fail(fmt("its inference.yml states lora_alpha {} at rank {}; "
                    "this reader applies a peft file at alpha = rank",
                    a.lora_alpha, a.lora_rank)());
  }
  const int H = c.hidden;
  struct One {
    const char* name;
    LoraSlot::BasisHead* h;
    int n;
    double shift;
  };
  const One heads[] = {
      {"proj_out.basis_proj", &slot.basis_video, c.video_patch_elems(),
       a.head_video_shift},
      {"audio_proj_out.basis_proj", &slot.basis_audio, c.audio_channels,
       a.head_audio_shift}};
  for (const One& o : heads) {
    if (!ad.has(o.name)) { continue; }
    LoraSlot::BasisHead& h = *o.h;
    h.n = o.n;
    h.basis = a.basis;
    h.shift = o.shift;
    if (!ad.bind(o.name, a.basis * o.n, H, &h.f) || h.f.banded()) {
      return fail(fmt("{} is not [{} x {}, rank] by [rank, {}]", o.name,
                      a.basis, o.n, H)());
    }
    const std::size_t nb = (std::size_t)a.basis * (std::size_t)o.n *
                           (std::size_t)h.f.rank;
    const auto* src = static_cast<const std::uint16_t*>(h.f.b.contents());
    h.b.resize(nb);
    for (std::size_t i = 0; i < nb; ++i) { h.b[i] = bf16_to_f32_(src[i]); }
    // The whole B is the CPU's to mix; the GPU keeps A alone.
    h.f.b = metal_compute::SharedBuffer{};
  }
  if (_mc->session() != nullptr) {
    _mc->session()->info(fmt(
        "MetalMiniMaxH3Transformer: '{}' carries AnyFlow 2.0 curvature "
        "heads -- {} bases at rank {}, laid at shifts {}/{}, folded a step "
        "at a time", path, a.basis, slot.basis_video.f.rank,
        a.head_video_shift, a.head_audio_shift));
  }
  return true;
}

const MetalMiniMaxH3Transformer::SamplingContract*
MetalMiniMaxH3Transformer::sampling_contract() const
{
  if (_contract.slot < 0 || (std::size_t)_contract.slot >= _lora.size() ||
      _lora[(std::size_t)_contract.slot].scale == 0.0f) {
    return nullptr;
  }
  return &_contract;
}

// HyperFlow's file layout, which is the only flow-map adapter there is:
//
//   header   hyperflow = "true", hyperflow_gate, hyperflow_sigmas (JSON
//            list, raw grid), hyperflow_video_shift / _audio_shift,
//            hyperflow_version, lora_alpha / lora_rank
//   tensors  transformer.endpoint_time_embedder.linear_{1,2}.lora_{A,B}
//            beside the ordinary per-block factors, f32
//
// The endpoint embedder has NO base weights in the file: upstream builds
// it as a deep copy of the checkpoint's own `time_embedder` taken BEFORE
// any adapter is injected, then gives it its own adapter. So here it is
// the base proj_in/proj_out plus end_in/end_out -- and NOT plus the base
// embedder's own adapter (time_in/time_out), which upstream's copy never
// saw.
bool
MetalMiniMaxH3Transformer::bind_flow_map_(lora::Adapter& ad,
                                          const std::string& path,
                                          LoraSlot& slot, std::string* err)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = "minimax-h3 lora: '" + path + "': " + m; }
    return false;
  };
  const Config& c = _cfg;
  // PRUNED (Config::curve_grid) the file has no timestep MLP. One that
  // an adapter adapts -- or a flow-map adapter's two -- runs on the
  // RELEASED MLP (Config::time_mlp_dir) and is projected onto the
  // curve's coordinates, the part it moves OFF the curve baked from the
  // released AdaLN (bake_adaln). Without that MLP its modules are
  // skipped and a flow map refused.
  if (c.pruned()) {
    const bool flow = ad.metadata("hyperflow") == "true" ||
                      ad.has("endpoint_time_embedder.linear_1") ||
                      ad.has("endpoint_time_embedder.proj_in");
    const bool mlp_mods = ad.has("time_embedder.linear_1") ||
                          ad.has("time_embedder.linear_2") ||
                          ad.has("time_embedder.proj_in") ||
                          ad.has("time_embedder.proj_out");
    if (!flow && !mlp_mods) { return true; }
    std::string berr;
    if (!ensure_curve_basis_(&berr)) {
      if (flow) {
        return fail("a flow-map adapter blends two timestep MLPs, and this "
                    "DiT is ComfyUI's pruned form, which has none: " + berr);
      }
      if (_mc->session() != nullptr) {
        _mc->session()->warn(fmt(
            "MetalMiniMaxH3Transformer: '{}' adapts the timestep MLP, and "
            "this DiT is ComfyUI's pruned form; those modules are skipped: "
            "{}", path, berr));
      }
      return true;
    }
  }
  // The timestep MLP, whichever adapter this is: diffusers' names
  // (`linear_1/2`) or this checkpoint's own (`proj_in/out`). It runs on
  // the host in f32 (see time_embed_), so these factors stay f32 on the
  // host too -- a flow-map adapter ships them in f32 deliberately, and
  // they would lose exactly what that keeps through the bf16 GPU path.
  auto mlp = [&](const std::string& pre, lora::HostFactors* in,
                 lora::HostFactors* out) {
    const bool diffusers = ad.has(pre + "linear_1") ||
                           ad.has(pre + "linear_2");
    ad.bind_host(pre + (diffusers ? "linear_1" : "proj_in"), c.time_hidden,
                 c.freq_dim, in);
    ad.bind_host(pre + (diffusers ? "linear_2" : "proj_out"), mlp_dim_(),
                 c.time_hidden, out);
  };
  mlp("time_embedder.", &slot.time_in, &slot.time_out);
  const bool header = ad.metadata("hyperflow") == "true";
  const bool tensors = ad.has("endpoint_time_embedder.linear_1") ||
                       ad.has("endpoint_time_embedder.proj_in");
  if (!header && !tensors) { return true; }   // an ordinary adapter
  if (!header || !tensors) {
    return fail(header
        ? "the header says HyperFlow but the file has no "
          "endpoint_time_embedder -- half a flow-map adapter"
        : "the file has an endpoint_time_embedder but no HyperFlow "
          "header, so its gate and grid are unknown");
  }
  mlp("endpoint_time_embedder.", &slot.end_in, &slot.end_out);
  // BOTH embedders fully adapted, or refuse. A flow-map file that bound
  // only some of them is not a weaker adapter but a different function
  // of (t, r) -- the gate blends two embeddings the model was trained
  // to see TOGETHER.
  if (slot.end_in.empty() || slot.end_out.empty() ||
      slot.time_in.empty() || slot.time_out.empty()) {
    return fail(fmt("the timestep embedders did not bind (base {}/{}, "
                    "endpoint {}/{}) -- shapes do not fit this DiT's "
                    "{} -> {} -> {} MLP",
                    !slot.time_in.empty(), !slot.time_out.empty(),
                    !slot.end_in.empty(), !slot.end_out.empty(),
                    c.freq_dim, c.time_hidden, mlp_dim_())());
  }
  FlowMap f;
  try {
    f.gate = std::stof(ad.metadata("hyperflow_gate"));
  } catch (...) {
    return fail("no readable `hyperflow_gate` in the header");
  }
  const std::string sv = ad.metadata("hyperflow_sigmas");
  if (!sv.empty()) {
    const FlexData arr = FlexData::from_json(sv);
    if (arr.is_array()) {
      const auto av = arr.as_array();   // a view: `arr` owns it
      for (std::size_t i = 0; i < av.size(); ++i) {
        f.sigmas.push_back((float)av[i].as_real(-1.0));
      }
    }
    // The contract diffusers' scheduler enforces on a grid it is handed:
    // strictly decreasing, at most 1, ending at EXACTLY 0.
    bool ok = f.sigmas.size() >= 2 && f.sigmas.front() <= 1.0f &&
              f.sigmas.back() == 0.0f;
    for (std::size_t i = 1; ok && i < f.sigmas.size(); ++i) {
      ok = f.sigmas[i] < f.sigmas[i - 1];
    }
    if (!ok) { return fail("`hyperflow_sigmas` is not a valid grid: " + sv); }
  }
  auto num = [&](const char* k) {
    try {
      const std::string v = ad.metadata(k);
      return v.empty() ? 0.0 : std::stod(v);
    } catch (...) {
      return 0.0;
    }
  };
  f.video_shift = num("hyperflow_video_shift");
  f.audio_shift = num("hyperflow_audio_shift");
  f.version     = ad.metadata("hyperflow_version");
  slot.flow     = std::move(f);
  slot.two_time = true;
  if (_mc->session() != nullptr) {
    _mc->session()->info(fmt(
        "MetalMiniMaxH3Transformer: '{}' is a FLOW-MAP adapter (HyperFlow "
        "{}): two-time timestep embedding, gate {:.4g}, {}-step grid, "
        "trained at shifts {:.4g}/{:.4g}", path, slot.flow.version,
        slot.flow.gate,
        slot.flow.sigmas.empty() ? 0 : (int)slot.flow.sigmas.size() - 1,
        slot.flow.video_shift, slot.flow.audio_shift));
  }
  return true;
}

int
MetalMiniMaxH3Transformer::flow_map_steps(const std::string& adapter_file)
{
  // The safetensors header is `u64 length` + that many bytes of JSON,
  // with the file's own facts under `__metadata__` as strings.
  std::ifstream f(adapter_file, std::ios::binary);
  if (!f) { return 0; }
  std::uint64_t n = 0;
  f.read(reinterpret_cast<char*>(&n), 8);
  if (!f || n == 0 || n > (std::uint64_t)64 << 20) { return 0; }
  std::string js((std::size_t)n, '\0');
  f.read(js.data(), (std::streamsize)n);
  if (!f) { return 0; }
  const FlexData hdr = FlexData::from_json(js);
  if (!hdr.is_object()) { return 0; }
  const auto o = hdr.as_object();
  if (!o.contains("__metadata__")) { return 0; }
  const FlexData md = o.at("__metadata__");
  if (!md.is_object()) { return 0; }
  const auto mo = md.as_object();
  if (!mo.contains("hyperflow") ||
      std::string(mo.at("hyperflow").as_string("")) != "true" ||
      !mo.contains("hyperflow_sigmas")) {
    return 0;
  }
  const FlexData g = FlexData::from_json(
      std::string(mo.at("hyperflow_sigmas").as_string("")));
  if (!g.is_array()) { return 0; }
  const std::size_t pts = g.as_array().size();
  return pts >= 2 ? (int)pts - 1 : 0;
}

bool
MetalMiniMaxH3Transformer::two_time_active() const
{
  // Flash's blend is the model's own: always on.
  if (_flow_builtin) { return true; }
  return _flow.slot >= 0 && (std::size_t)_flow.slot < _lora.size() &&
         _lora[(std::size_t)_flow.slot].scale != 0.0f;
}

bool
MetalMiniMaxH3Transformer::set_flash_steps(int steps, std::string* err)
{
  if (!_flow_builtin) {
    if (err != nullptr) { *err = "not a HyperFlow H3 Flash DiT"; }
    return false;
  }
  const auto it = _flash_grids.find(steps);
  if (it == _flash_grids.end()) {
    if (err != nullptr) {
      std::string have;
      for (const auto& [n, g] : _flash_grids) {
        have += (have.empty() ? "" : ", ") + std::to_string(n);
      }
      *err = fmt("HyperFlow H3 Flash samples {} steps, not {}", have,
                 steps)();
    }
    return false;
  }
  _flow.sigmas = it->second;
  return true;
}

std::vector<int>
MetalMiniMaxH3Transformer::flash_step_counts() const
{
  std::vector<int> out;
  for (const auto& [n, g] : _flash_grids) { out.push_back(n); }
  return out;
}

bool
MetalMiniMaxH3Transformer::begin_tp_generation(std::shared_ptr<TpChannel> ch,
                                               std::string* err,
                                               std::uint64_t first_seq)
{
  auto fail = [&](const std::string& why) {
    if (err != nullptr) { *err = "tensor parallel: " + why; }
    return false;
  };
  end_tp_generation();
  if (!_cfg.tp.active()) { return fail("this model is not a rank"); }
  if (!ch) { return fail("no channel to the other ranks"); }
  // Lanes 0-3 a block's band partials (_tp_part); 4 a training step's
  // (_tp_send: the trainer's exchanges, posted in its stream).
  auto pipe = std::make_unique<TpOverlap>(_mc, ch, 5, TpDType::kBF16);
  if (!pipe->valid()) {
    return fail("no events or thread for the exchanges");
  }
  _tp_ch = std::move(ch);
  _tp_pipe = std::move(pipe);
  _tp_seq = first_seq;
  // The stop the stage set before the clip, which the channel polls while
  // it waits on the others.
  try {
    _tp_ch->set_stop(_stream_stop);
  } catch (...) {
  }
  return true;
}

void
MetalMiniMaxH3Transformer::end_tp_generation()
{
  if (_tp_pipe == nullptr && !_tp_ch) { return; }
  // AN EXCHANGE STILL WAITING ON A PEER would hold the worker the join
  // below waits for: a forward that ended early (its later partials
  // never committed, abandoned by TpEnd) or a failed one, whose peer may
  // be gone. The channel is told to stop waiting first -- set_stop may
  // come at any time -- and a channel that polls returns.
  if (_tp_pipe != nullptr && _tp_ch &&
      (_tp_pipe->pending() || _tp_pipe->failed())) {
    try {
      _tp_ch->set_stop([]() { return true; });
    } catch (...) {
    }
  }
  // The worker joined (abandoning what is posted), so no exchange of a
  // buffer is in flight; then every buffer the channel was handed is
  // forgotten before the channel goes -- a transport may keep a device's
  // registration of each past the channel (TpChannel::forget). Each is
  // handed to the next generation's channel afresh.
  _tp_pipe.reset();
  if (_tp_ch) {
    if (_tp_bulk != nullptr) { _tp_bulk->forget(*_tp_ch); }
    for (const SharedBuffer* b :
         {&_tp_send, &_tp_others, &_tp_part[0], &_tp_part[1],
          &_tp_part[2], &_tp_part[3], &_tp_recv[0], &_tp_recv[1],
          &_tp_recv[2], &_tp_recv[3]}) {
      if (b->empty()) { continue; }
      try {
        _tp_ch->forget(b->contents(), b->byte_size());
      } catch (...) {
      }
    }
    try {
      _tp_ch->set_stop({});
    } catch (...) {
    }
  }
  _tp_ch.reset();
  _tp_seq = 0;
  _tp_meet = false;
}

bool
MetalMiniMaxH3Transformer::tp_bulk(const void* mine, void* others,
                                   std::size_t bytes, TpDType dtype,
                                   std::string* err)
{
  if (_tp_pipe == nullptr) {
    if (err != nullptr) { *err = "tensor parallel: no generation is open"; }
    return false;
  }
  if (_tp_bulk == nullptr) { _tp_bulk = std::make_unique<TpBulk>(_mc); }
  std::string e;
  if (!_tp_bulk->exchange(*_tp_pipe, mine, others, bytes, dtype, &_tp_seq,
                          &e)) {
    if (err != nullptr) { *err = "tensor parallel: " + e; }
    return false;
  }
  return true;
}

MetalMiniMaxH3Transformer::~MetalMiniMaxH3Transformer()
{
  // A rank's generation, if one is still open: the worker joined and its
  // buffers forgotten before the members they live in go.
  end_tp_generation();
  // GIVE THE POOL BACK. Freeing a wired buffer unwires it in the kernel,
  // so the machine recovers either way -- but the pool's own counter
  // would not, and a DiT that is destroyed after every clip (the
  // ordinary `unload_when_idle: destroy` path) would leak its whole
  // share of the budget per clip until nothing could wire at all.
  if (_wire.on()) {
    wire_fixed_(false);
    for (std::size_t L = 0; L < _blocks.size(); ++L) {
      wire_block_(_blocks[L], false);
      wire_lora_((int)L, false);
    }
    _slot[0] = Block{};
    _slot[1] = Block{};
  }
}

std::unique_ptr<MetalMiniMaxH3Transformer>
MetalMiniMaxH3Transformer::load(const std::string& dit_dir, MetalCompute* mc,
                                const Config& cfg, bool stream_blocks,
                                const std::vector<LoraSpec>& loras)
{
  return load(WeightSet::open(resolve_dit_dir(dit_dir, cfg.partition),
                             nullptr),
              mc, cfg, stream_blocks, loras);
}

std::unique_ptr<MetalMiniMaxH3Transformer>
MetalMiniMaxH3Transformer::load(std::shared_ptr<WeightSet> ws_in,
                                MetalCompute* mc, const Config& cfg_in,
                                bool stream_blocks,
                                const std::vector<LoraSpec>& loras)
{
  if (mc == nullptr || !ws_in) { return nullptr; }
  WeightSet& ws = *ws_in;
  // PI-H3 ON FLASH (Config::curve_from): the stock pruned DiT's curve
  // table and AdaLN in place of Flash's two-time path -- this model then
  // IS the pruned form, its blocks Flash's. Its table's shape decides
  // the AdaLN's input from here on.
  Config cfg = cfg_in;
  std::shared_ptr<WeightSet> curve_ws;
  if (cfg.flash && !cfg.curve_from.empty()) {
    std::string cerr;
    if (!on_stock_curve(cfg, &cerr)) {
      if (mc->session() != nullptr) {
        mc->session()->error(fmt("MetalMiniMaxH3Transformer: pi-H3 on "
                                 "HyperFlow H3 Flash: {}", cerr));
      }
      return nullptr;
    }
    curve_ws = open_weight_set(cfg.curve_from, mc->session());
    if (!curve_ws) { return nullptr; }
  }
  auto m = std::unique_ptr<MetalMiniMaxH3Transformer>(
      new MetalMiniMaxH3Transformer());
  m->_ws = std::move(ws_in);
  m->_curve_ws = curve_ws;
  m->_mc = mc;
  m->_cfg = cfg;
  // Honored HERE rather than only in the stage so the tests and the
  // offline tools can force either mode: streaming has to be provably
  // the same function as preloading, and that is checked by running one
  // golden both ways.
  if (const char* e = std::getenv("VPIPE_H3_STREAM")) {
    stream_blocks = (std::atoi(e) != 0);
  }
  m->_stream_blocks = stream_blocks;
  // A RANK OF A SPLIT DiT (Config::tp) is a narrower H3: its heads and
  // feed-forward rows are the share's from here on, every scratch and
  // GEMM sized by them. What it cannot do yet is refused here, by name,
  // rather than computed wrong: each of these reads or holds the whole
  // width of a projection a rank has only a share of.
  if (cfg.tp.active()) {
    auto refuse = [&](const char* why) {
      if (mc->session() != nullptr) {
        mc->session()->error(fmt("MetalMiniMaxH3Transformer: tensor "
                                 "parallel: {}", why));
      }
      return nullptr;
    };
    const TpShare& t = cfg.tp;
    if (t.n_heads != cfg.n_heads || t.n_ffn != cfg.ffn) {
      return refuse("the share is of another model's widths");
    }
    // HyperFlow H3 Flash: its low-rank pairs are cut to the share as an
    // adapter's factors are (load_lowrank_, tp_cut_factors_).
    // ITS ANE TIER is its share's: the feed-forward module the share's
    // rows wide (fc1 / fc2 cut by them), the qkv module its heads' -- each
    // staged from the cut projections, its output a partial sum the
    // exchange completes as the GPU's is. A rank bands with it as without
    // (band_rows), each band's rows split between the two engines
    // (block_banded), so its exchanges stay under the next band's work and
    // its peer, ANE or not, cuts the same bands.
    // Its blocks stream, then are kept, as any H3's: each streamed block
    // is its share cut afresh (load_block_ -> tp_linear_) on the per-block
    // path, never a slot -- a slot refills a block by its tensors whole.
    // Its int8 tier and its adapters are its share's: the projections
    // cut and then converted (tp_fast_), the factors bound at the
    // checkpoint's widths and cut alike (tp_cut_lora_).
    // Its channel is a generation's (begin_tp_generation), not the
    // model's: the weights may outlive a clip, the link may not.
    m->_cfg = rank_config(m->_cfg);
  }
  // Everything loaded HERE is kept for the model's life, so it is cached
  // whichever mode we are in. Only the 50 main blocks stream, and they do
  // it in forward().
  const Retain r = Retain::Cached;

  // BF16 metallibs, reached by name with the SAME *_f16 entry points.
  // bf16 for the reason every DiT here runs bf16: f16's 65504 ceiling is
  // inside the range this residual stream reaches, and the reference is
  // bf16 anyway.
  m->_lib_gemm = mc->load_library("dense_gemm_bf16");
  m->_lib_elt  = mc->load_library("llm_elementwise_bf16");
  m->_lib_rms  = mc->load_library("rms_norm_bf16");
  m->_lib_rope = mc->load_library("rope_bf16");
  m->_fn_gemm      = m->_lib_gemm.function("dense_gemm_t_bm64_f16");
  // The accumulating twin, for a runtime LoRA's second factor. Optional:
  // a build without it simply cannot attach one, which bind_lora_ reports
  // rather than silently applying half an adapter.
  m->_fn_gemm_acc  = m->_lib_gemm.function("dense_gemm_t_bm64_acc_f16");
  m->_fn_gemm_acc_band =
      m->_lib_gemm.function("dense_gemm_t_bm64_acc_band_f16");
  m->_lora_band_off = std::getenv("VPIPE_H3_LORA_NO_BAND") != nullptr;
  m->_fn_rms       = m->_lib_rms.function("rms_norm_fast_f16");
  m->_fn_rms_heads = m->_lib_rope.function("rms_norm_heads_strided_f16");
  m->_fn_trope = m->_lib_rope.function("transpose_rope_half_part_ftab_f16");
  // The transpose-free twin. Optional: a build without it simply keeps
  // the transposing path, which is correct and only slower.
  m->_fn_rope_ip = m->_lib_rope.function("rope_half_part_ftab_inplace_f16");
  // The banded forward's (band_rows); without it the sequence runs whole.
  m->_fn_trope_band =
      m->_lib_rope.function("transpose_rope_half_part_ftab_band_f16");
  m->_fn_modulate  = m->_lib_elt.function("adaln_modulate_idx_f16");
  m->_fn_ln_plain  = m->_lib_elt.function("layer_norm_plain_f16");
  m->_fn_gated     = m->_lib_elt.function("gated_residual_idx_f16");
  // The fused fc1 is [GATE | up] and the block computes silu(gate)*up.
  // Measured against a ComfyUI golden: gate-first 0.0058, value-first
  // 0.2524. A wrong choice here is silent -- a plausible, wrong
  // activation in every block. The video VAE's decoder is the same.
  //
  // The two references LOOK like they disagree and do not.
  //
  // diffusers implements [value; gate] -- its generic `SwiGLU` chunks
  // the fused projection and returns `value * silu(gate)` -- and it
  // never sees these bytes, because
  // `scripts/convert_minimax_h3_to_diffusers.py` SWAPS the two halves as
  // it writes `mlp.fc1` out as `ff.net.0.proj`. Upstream states the raw
  // layout there in as many words: "the reference computes
  // fc2(silu(gate) * value) from a fused [gate; value]; diffusers'
  // SwiGLU computes value * silu(gate) from a fused [value; gate], so
  // the two halves swap places."
  //
  // So a diffusers-FORMAT checkpoint is value-first, the raw MiniMaxAI
  // release is gate-first, and both are right about their own bytes.
  // Re-checked on diffusers main 175fe6b2 (2026-08-12): unchanged, and
  // nothing to report upstream. What the raw layout is was never in
  // dispute; only our reading of a file that describes the CONVERTED
  // one was.
  m->_fn_swiglu = m->_lib_elt.function("swiglu_split_gate_first_f16");
  m->_fn_transpose = m->_lib_elt.function("transpose_abd_f16");
  m->_fn_residual  = m->_lib_elt.function("residual_add_f16");
  m->_fn_bias_add  = m->_lib_elt.function("bias_add_rows_f16");
  m->_fn_fill_zero = m->_lib_elt.function("fill_zero_f16");
  // A ControlNet's hint scale (attach_control).
  m->_fn_scale_inplace = m->_lib_elt.function("scale_inplace_f16");
  // The blit a baked AdaLN needs when an adapter has to be added on top.
  m->_fn_copy      = m->_lib_elt.function("copy_f16");
  // The per-head row copies (Sol's band gather, the streaming K/V).
  (void)m->_head_rows.load(mc);
  m->_fn_nan_trip  = m->_lib_elt.function("nan_tripwire_f16");
  {
    m->_lib_sdpa = mc->load_library("sdpa_bf16");
    m->_fn_sdpa = m->_lib_sdpa.function("sdpa_full_f16");
  }
  if (!m->_fn_gemm.valid() || !m->_fn_rms.valid() ||
      !m->_fn_rms_heads.valid() || !m->_fn_trope.valid() ||
      !m->_fn_modulate.valid() || !m->_fn_gated.valid() ||
      !m->_fn_swiglu.valid() || !m->_fn_transpose.valid() ||
      !m->_fn_bias_add.valid() || !m->_fn_sdpa.valid() ||
      !m->_fn_residual.valid()) {
    return nullptr;
  }
  // Steel flash-attention. The scalar sdpa_full_f16 is O(seq^2) at a few
  // percent of peak and this model's sequences are video-sized, so the
  // fallback is a correctness A/B rather than a path anyone should run.
  m->_lib_attn = mc->load_library("attn_steel");
  m->_attn_p_main = mc->make_shared_buffer(sizeof(float) * 64);
  m->_attn_p_text = mc->make_shared_buffer(sizeof(float) * 64);
  m->_steel_ok = m->_lib_attn.valid() && !m->_attn_p_main.empty() &&
                 !m->_attn_p_text.empty() && cfg.head_dim == 128 &&
                 std::getenv("VPIPE_H3_NO_STEEL_ATTN") == nullptr;
  // On M5 the same flash attention runs on the matrix units
  // (attn_steel_nax, bq=64/bk=32, matmul2d QK^T and P*V with the online
  // softmax register-resident) instead of the simdgroup ALU kernel
  // (bq=32/bk=16). IDENTICAL AttnParams, function-constant and
  // threadgroup contract -- only the tile sizes and the kernel differ --
  // which is why this is a function swap and not a second code path.
  // head_dim 128 + bf16 is exactly the entry FLUX.2 and Krea-2 already
  // use. VPIPE_H3_NO_ATTN_NAX forces the ALU kernel (A/B).
  if (m->_steel_ok && mc->supports_matrix_cores() &&
      std::getenv("VPIPE_H3_NO_ATTN_NAX") == nullptr) {
    m->_lib_attn_nax = mc->load_library("attn_steel_nax");
    m->_attn_nax = m->_lib_attn_nax.valid();
  }
  // FUSED ATTENTION: let steel address the activations where they
  // already are instead of transposing four [seq, inner] buffers per
  // block into and out of a head-major layout it never required. See
  // the strides in fill() below, and the header for what each bit costs.
  //
  // The default is the OUT bit alone: the q/k/v half was measured and
  // loses. VPIPE_H3_FUSED_ATTN overrides with an explicit mask (0 for
  // the old path, 3 for both).
  {
    int want = kFusedAttnOut;
    if (const char* e = std::getenv("VPIPE_H3_FUSED_ATTN")) {
      if (*e != '\0') { want = std::atoi(e); }
    }
    m->_fused_attn = 0;
    if (m->_steel_ok) {
      m->_fused_attn = want & kFusedAttnOut;
      // Steel only -- the scalar sdpa_full_f16 fallback reads contiguous
      // [H, seq, D] and has no stride to give it. The head-major windows
      // therefore stay allocated: the fallback is what runs if the steel
      // functions fail to build, and it has to have somewhere to work.
      if ((want & kFusedAttnQkv) != 0 && m->_fn_rope_ip.valid()) {
        m->_fused_attn |= kFusedAttnQkv;
      }
    }
  }

  // Quantization block from the checkpoint's own config.json.
  {
    std::ifstream qin(std::filesystem::path(ws.dir()) / "config.json");
    if (qin) {
      FlexData fd;
      try {
        fd = FlexData::from_json(qin);
      } catch (...) {
        fd = FlexData::make_null();
      }
      if (fd.is_object()) {
        auto o = fd.as_object();
        if (o.contains("quantization")) {
          FlexData q = o.at("quantization");
          if (q.is_object()) {
            auto qo = q.as_object();
            const int b = qo.contains("bits") ? (int)qo.at("bits").as_int(0) : 0;
            if (b == 4 || b == 8) { m->_quant_bits = b; }
            if (qo.contains("group_size")) {
              m->_quant_group = (int)qo.at("group_size").as_int(64);
            }
          }
        }
      }
    }
  }
  // The checkpoint's LAYOUT and its FP8 / int8 weights, surveyed before
  // anything loads: linear_ asks the survey what it is reading. An
  // encoding this build cannot decode (block scales, NVFP4, int8 with no
  // record) and a diffusers-named file with a tensor the translation
  // cannot place are refused HERE, by name -- either would otherwise
  // surface as a missing tensor several lines on, which names the wrong
  // cause.
  {
    const SessionContextIntf* sess = mc->session();
    const MetalLlamaWeights& src = ws.src();
    if (const std::string u = minimax_h3::untranslatable_tensor(src);
        !u.empty()) {
      if (sess != nullptr) {
        sess->warn(fmt("minimax-h3: '{}' is an H3 DiT in the diffusers "
                       "naming, but tensor '{}' has no H3 name, so the "
                       "checkpoint cannot be read whole", ws.dir(), u));
      }
      return nullptr;
    }
    // ComfyUI's int8 too (a community checkpoint saved by ComfyUI): every
    // widening here carries its rotation (Linear::f8_rot), and so does
    // the ANE's staging (AneFfnSource::kInt8 / kW4A8).
    std::string ferr;
    if (!fp8::scan(src, &m->_f8, &ferr, /*int8=*/true, /*nvfp4=*/true)) {
      if (sess != nullptr) {
        sess->warn(fmt("minimax-h3: '{}': {}", ws.dir(), ferr));
      }
      return nullptr;
    }
    if (m->_f8.any()) {
      m->_f8_widen = widen_of_(src, m->_f8, m->_cfg);
      // A native W4A8 weight's per-GEMM decode (gemm_); optional, as the
      // ConvRot quantizer is: without it W4A8 widens per GEMM instead.
      m->_lib_dq = mc->load_library("affine_dequant_bf16");
      m->_fn_w4a8_i8 = m->_lib_dq.function("w4a8_to_i8");
      if (!m->_fp8x.load(mc)) {
        if (sess != nullptr) {
          sess->warn(fmt("minimax-h3: '{}' stores FP8 weights and the FP8 "
                         "expansion kernels did not load", ws.dir()));
        }
        return nullptr;
      }
      std::size_t fp8_bytes = 0, n_scaled = 0, n_i8 = 0, n_rot = 0;
      std::size_t n_w4 = 0, n_nv = 0;
      int rot = 0;
      std::string first_i8, first_w4, first_nv;
      for (const auto& [n, fw] : m->_f8.weights) {
        if (const auto* ti = src.info(n); ti != nullptr) {
          fp8_bytes += (std::size_t)ti->nbytes;
        }
        if (!fw.scale.empty()) { ++n_scaled; }
        if (fw.format == fp8::Format::kI8) {
          ++n_i8;
          if (first_i8.empty()) { first_i8 = n; }
        }
        if (fw.format == fp8::Format::kNVFP4) {
          ++n_nv;
          if (first_nv.empty()) { first_nv = n; }
          if (const auto* ai = src.info(fw.s_rel); ai != nullptr) {
            fp8_bytes += (std::size_t)ai->nbytes;
          }
        }
        if (fw.format == fp8::Format::kW4A8) {
          ++n_w4;
          if (first_w4.empty()) { first_w4 = n; }
          for (const std::string& a : {fw.s_rel, fw.codebook}) {
            if (const auto* ai = src.info(a); ai != nullptr) {
              fp8_bytes += (std::size_t)ai->nbytes;
            }
          }
        }
        if (fw.rot_group > 0) {
          ++n_rot;
          rot = std::max(rot, fw.rot_group);
        }
      }
      // The int8 widening kernels are optional host kernels: a host
      // older than them runs FP8 and refuses int8 here, by name.
      if (n_i8 > 0 && !m->_fp8x.int8_valid()) {
        if (sess != nullptr) {
          sess->warn(fmt("minimax-h3: '{}' stores int8 weights ('{}' among "
                         "{}) and this host has no int8 widening kernels",
                         ws.dir(), first_i8, n_i8));
        }
        return nullptr;
      }
      if (n_w4 > 0 && !m->_fp8x.w4a8_valid()) {
        if (sess != nullptr) {
          sess->warn(fmt("minimax-h3: '{}' stores W4A8 weights ('{}' among "
                         "{}) and this host has no W4A8 widening kernel",
                         ws.dir(), first_w4, n_w4));
        }
        return nullptr;
      }
      if (n_nv > 0 && !m->_fp8x.nvfp4_valid()) {
        if (sess != nullptr) {
          sess->warn(fmt("minimax-h3: '{}' stores NVFP4 weights ('{}' among "
                         "{}) and this host has no NVFP4 widening kernel",
                         ws.dir(), first_nv, n_nv));
        }
        return nullptr;
      }
      if (sess != nullptr) {
        sess->info(fmt(
            "MetalMiniMaxH3Transformer: {} checkpoint{} -- {} tensors "
            "({} MB){} kept as {} codes and widened per GEMM{}",
            n_nv == m->_f8.weights.size() ? "NVFP4"
            : n_w4 == m->_f8.weights.size() ? "W4A8"
            : n_i8 == m->_f8.weights.size() ? "int8"
            : n_i8 + n_w4 + n_nv > 0       ? "FP8 / int8 / 4-bit"
                                          : "FP8",
            src.has("blocks.0.attn.qkv_proj.q.weight")
                ? std::string(" (diffusers layout, read under H3's names)")
                : std::string(),
            m->_f8.weights.size(), fp8_bytes >> 20,
            n_scaled > 0 ? fmt(", {} of them scaled", n_scaled)()
                         : std::string(),
            n_w4 + n_nv > 0 ? "4-bit" : n_i8 > 0 ? "8-bit" : "FP8",
            n_rot > 0 ? fmt(" ({} ConvRot-rotated, groups up to {}, "
                            "un-rotated as they widen)", n_rot, rot)()
                      : std::string()));
      }
    }
  }
  if (m->_quant_bits > 0) {
    const std::string g = "g" + std::to_string(m->_quant_group);
    m->_lib_qmm = mc->load_library("affine_qmm_steel_bf16");
    m->_fn_qmm4 = m->_lib_qmm.function("affine_qmm_steel_w4" + g);
    m->_fn_qmm8 = m->_lib_qmm.function("affine_qmm_steel_w8" + g);
    if (!m->_fn_qmm4.valid() || !m->_fn_qmm8.valid()) { return nullptr; }
    m->_qmm_tile = 0;
    m->_fn_qmm4_bm64 = m->_lib_qmm.function("affine_qmm_steel_w4" + g + "_bm64");
    m->_fn_qmm8_bm64 = m->_lib_qmm.function("affine_qmm_steel_w8" + g + "_bm64");
    if (m->_fn_qmm4_bm64.valid() && m->_fn_qmm8_bm64.valid()) {
      m->_qmm_tile = 1;
      m->_fn_qmm4_bm128 =
          m->_lib_qmm.function("affine_qmm_steel_w4" + g + "_bm128");
      m->_fn_qmm8_bm128 =
          m->_lib_qmm.function("affine_qmm_steel_w8" + g + "_bm128");
      if (m->_fn_qmm4_bm128.valid() && m->_fn_qmm8_bm128.valid()) {
        m->_qmm_tile = 2;
      }
    }
    if (const char* t = std::getenv("VPIPE_H3_QMM_TILE")) {
      m->_qmm_tile = std::min(m->_qmm_tile, std::atoi(t));
    }
    // The fused-SwiGLU FF. Group 64 only -- that is the width the fused
    // entry points are built for, and a g32 checkpoint has no g32 twin to
    // fall back to. Decided BEFORE any block loads, because load_block_
    // interleaves fc1 when it is set.
    if (m->_quant_group == 64 &&
        std::getenv("VPIPE_H3_NO_FUSED_FF") == nullptr) {
      m->_fn_qmm_swiglu4 = m->_lib_qmm.function("affine_qmm_swiglu_w4g64");
      m->_fn_qmm_swiglu8 = m->_lib_qmm.function("affine_qmm_swiglu_w8g64");
      m->_fn_qmm_swiglu4_bm64 =
          m->_lib_qmm.function("affine_qmm_swiglu_w4g64_bm64");
      m->_fn_qmm_swiglu8_bm64 =
          m->_lib_qmm.function("affine_qmm_swiglu_w8g64_bm64");
      m->_fuse_ff = m->_fn_qmm_swiglu4.valid() && m->_fn_qmm_swiglu8.valid();
    }
    // A runtime LoRA on `mlp.fc1` and the fused SwiGLU are mutually
    // exclusive: the fused epilogue writes silu(gate)*up straight out of
    // the accumulator, so there is no [rows, 2*ffn] pre-activation for a
    // delta to be added to. This has to be settled HERE, before any block
    // loads -- load_block_ interleaves fc1's rows when the fusion is on,
    // and an interleaved weight cannot then take the split path.
    //
    // BOTH spellings, and EVERY slot. bind_lora_ reaches fc1 from the
    // diffusers decomposition too (`ff.net.0.proj`, halves swapped), and
    // a file asked only about `.mlp.fc1.` would leave the fusion on and
    // that adapter's fc1 delta silently dropped -- visible only on a
    // machine without matrix cores, since `_use_mma2` turns the fusion
    // off anyway. One adapter needing the split path settles it for all
    // of them: the weight layout is the block's, not the adapter's.
    for (const LoraSpec& sp : loras) {
      if (!m->_fuse_ff || sp.path.empty()) { continue; }
      if (lora::Adapter::file_touches(sp.path, ".mlp.fc1.lora_") ||
          lora::Adapter::file_touches(sp.path, ".ff.net.0.proj.lora_")) {
        m->_fuse_ff = false;
        if (mc->session() != nullptr) {
          mc->session()->log_debug(fmt(
              "MetalMiniMaxH3Transformer: fused SwiGLU off -- a LoRA adapts "
              "mlp.fc1, whose delta has to land before the activation"));
        }
      }
    }
  }

  // ---- M5 matrix cores: dequant-once -> dense matmul2d ------------------
  // The block GEMMs are 71% of a step and run at 83-86% of this GPU's ALU
  // ceiling, so on a machine WITHOUT matrix cores there is nothing left to
  // win there. On M5 there is: matmul2d is a different pipe, and the four
  // DiTs already on it (FLUX.2, Krea-2, Boogu, Qwen-Image-Edit) measure
  // 2.4-3.3x over the steel quantized GEMM at these shapes.
  //
  // The design is theirs and is NOT obvious: dequantize the whole weight
  // ONCE into a bf16 scratch and run a plain dense matmul2d on it, rather
  // than dequantizing tiles inside a fused quantized kernel. Fused loses
  // (0.5-0.6x) because manual threadgroup staging defeats matmul2d's
  // internal pipelining -- it wants to drive the tiled loop from device
  // memory itself. The dequant is one pass over the weight against M rows
  // of GEMM, so it amortizes at exactly the M where the tile does.
  //
  // THE TUNE CEILING IS NOT A MATRIX-CORE FACT, and it used to be set as
  // if it were -- inside the block below, so a box without matrix units
  // kept the member's default while tune_qmm_(), which runs on EVERY
  // box, read it. Two consequences, and the second is the one that
  // matters: VPIPE_H3_TUNE_ROWS silently did nothing there, and the
  // ceiling differed between an M4 and an M5 without anybody asking it
  // to -- so the same geometry shared a tuned route on one box and
  // re-measured on the other. Hoisted; the split's bucket below stays
  // inside, because THAT is matrix-core only.
  m->_tune_ceiling = tune_ceiling_();
  // Gated on the capability, never on a model name: supports_matrix_cores()
  // is supportsFamily(Apple10), i.e. "M5 or newer". VPIPE_H3_NO_MMA2 forces
  // steel for the A/B.
  if (mc->supports_matrix_cores() &&
      std::getenv("VPIPE_H3_NO_MMA2") == nullptr) {
    m->_lib_dense_mma = mc->load_library("dense_gemm_mma_bf16");
    m->_fn_dense_mma = m->_lib_dense_mma.function("dense_gemm_mma_t_n128_f16");
    m->_fn_dense_mma_deep =
        m->_lib_dense_mma.function("dense_gemm_mma_t_n128x256_f16");
    m->_fn_dense_mma_tn2 =
        m->_lib_dense_mma.function("dense_gemm_mma_t_n128x256_tn2_f16");
    m->_fn_lora_a64 =
        m->_lib_dense_mma.function("dense_gemm_mma_t_scaled_f16");
    m->_fn_lora_a128 =
        m->_lib_dense_mma.function("dense_gemm_mma_t_n128_scaled_f16");
    m->_fn_lora_b128 =
        m->_lib_dense_mma.function("dense_gemm_mma_t_n128_acc_f16");
    m->_fn_lora_b256 =
        m->_lib_dense_mma.function("dense_gemm_mma_t_n128x256_acc_f16");
    m->_fn_lora_fused128 =
        m->_lib_dense_mma.function("dense_gemm_mma_t_n128_lora_f16");
    m->_fn_lora_fused256 =
        m->_lib_dense_mma.function("dense_gemm_mma_t_n128x256_lora_f16");
    m->_fn_lora_b128_band =
        m->_lib_dense_mma.function("dense_gemm_mma_t_n128_acc_band_f16");
    m->_fn_lora_b256_band =
        m->_lib_dense_mma.function("dense_gemm_mma_t_n128x256_acc_band_f16");
    m->_fn_lora_fused128_band =
        m->_lib_dense_mma.function("dense_gemm_mma_t_n128_lora_band_f16");
    m->_fn_lora_fused256_band =
        m->_lib_dense_mma.function("dense_gemm_mma_t_n128x256_lora_band_f16");
    // Forces the ADAPTER back onto the steel pair while leaving the base
    // projections on the matrix cores. That separation is the point:
    // VPIPE_H3_NO_MMA2 moves the base too, so the difference it produces
    // is not the adapter's. Read at load rather than per encode so two
    // models in ONE process can take different routes -- which is what
    // minimax_h3_lora.runtime_adapter_routes_agree needs.
    m->_lora_mma_off = std::getenv("VPIPE_H3_NO_LORA_MMA") != nullptr;
    // Keeps the adapter on the matrix cores but encodes its second GEMM
    // as its own dispatch, which is the A/B for the FOLD alone.
    m->_lora_fuse_off = std::getenv("VPIPE_H3_NO_LORA_FUSE") != nullptr;
    if (const char* e = std::getenv("VPIPE_H3_LORA_FUSE_MAX_K")) {
      m->_lora_fuse_max_k = std::atoi(e);
    }
    m->_use_mma2 = m->_fn_dense_mma.valid() && m->_fn_dense_mma_deep.valid();
    // A quantized checkpoint additionally needs the dequant kernels; a
    // dense one feeds the same tiles its bf16 weight directly.
    if (m->_use_mma2 && m->_quant_bits > 0) {
      const std::string g = "g" + std::to_string(m->_quant_group);
      m->_lib_dequant = mc->load_library("affine_dequant_bf16");
      m->_fn_dequant4 = m->_lib_dequant.function("affine_dequant_w4" + g);
      m->_fn_dequant8 = m->_lib_dequant.function("affine_dequant_w8" + g);
      if (!m->_fn_dequant4.valid() || !m->_fn_dequant8.valid()) {
        m->_use_mma2 = false;   // stay on steel qmm
      }
    }
    if (const char* e = std::getenv("VPIPE_H3_MMA_MIN_M")) {
      m->_mma_min_m = std::atoi(e);
    }
    // Dynamic-int8 accelerated GEMMs (opt-in, LOSSY), tried first in
    // gemm_mma_ once the dense weight exists. bf16 kernels: this DiT's
    // activations, dequant scratch and output are all bf16.
    m->_i8 = h3_i8_context_(mc, cfg);
    // The int8 LAYOUT for the main blocks (see Config::i8_tier), decided
    // here because load_block_ reads it. Not under the ANE tier, whose
    // stagers read the checkpoint's weights as they are.
    m->_i8_layout = h3_i8_layout_(m->_i8.get(), cfg);
    if (m->_i8_layout && mc->session() != nullptr) {
      const int fg = m->_i8->fast_group(cfg.hidden);
      // ComfyUI ConvRot-256 codes the token tier runs as stored (the
      // test i8_linear_ makes per projection).
      // Every OTHER quantized file's block projection (FP8, NVFP4, int8 on
      // the fast tier) is not converted into the layout: it is widened per
      // GEMM and takes the ACCURATE route, so on a ComfyUI int8 file the
      // fast tier is the accurate one (i8_linear_).
      std::size_t n_cr = 0, n_f8 = 0;
      const bool cr_on =
          fg == I8GemmContext::kTokenGroup && m->_i8->convrot_available() &&
          !(std::getenv("VPIPE_H3_CONVROT_NATIVE") != nullptr &&
            std::atoi(std::getenv("VPIPE_H3_CONVROT_NATIVE")) == 0);
      for (const auto& [n, fw] : m->_f8.weights) {
        if (n.compare(0, 7, "blocks.") != 0) { continue; }
        const bool cr = cr_on && fw.rot_group == 256 &&
                        (fw.format == fp8::Format::kI8 ||
                         fw.format == fp8::Format::kW4A8);
        n_cr += cr;
        n_f8 += !cr;
      }
      mc->session()->info(fmt(
          "MetalMiniMaxH3Transformer: the main blocks' projections take the "
          "{} int8 tier ({}){}{}",
          fg == I8GemmContext::kTokenGroup ? "TOKEN" : "FAST",
          fg != I8GemmContext::kTokenGroup
              ? fmt("rotated, group {}", fg)()
          : m->_i8->token_rotated()
              ? "per channel x per token, Hadamard-256 rotated; " +
                    m->_i8->token_kernel() + " GEMM"
          : "per channel x per token; a Draw Things i8x checkpoint's "
            "codes as stored; " + m->_i8->token_kernel() + " GEMM",
          n_cr > 0 ? fmt("; {} ComfyUI ConvRot projection(s) run their "
                         "codes as stored", n_cr)()
                   : std::string(),
          n_f8 > 0 ? fmt("; {} of the file's quantized projection(s) are "
                         "NOT in the layout -- widened per GEMM, they run "
                         "the ACCURATE route{}", n_f8,
                         fg != I8GemmContext::kTokenGroup
                             ? " (the token tier runs a ComfyUI int8 "
                               "ConvRot file's codes as stored)"
                             : "")()
                   : std::string()));
    }
    // Deep-K split for the FF down projection. bf16 libraries: the fold
    // writes this DiT's element type.
    m->_splitk.load(mc, m->_lib_dense_mma, m->_lib_elt);
    // The split is tuned at the same ceiling the route is, so two
    // geometries above it share one answer instead of re-measuring it.
    m->_splitk.m_bucket = m->_tune_ceiling;
  }
  // Sol-Attn (opt-in, LOSSY): approximate attention by routing whole KV
  // blocks. Loaded here rather than inside the matrix-core block above
  // because it has nothing to do with matmul2d -- the kernels are plain
  // simdgroup code and run on any box.
  //
  // A FAILED LOAD REFUSES THE MODEL rather than falling back to dense.
  // Dense attention under a config that asked for Sol is not a slower
  // answer, it is a different one at a different memory cost, and a run
  // that silently produced it would be reported as a Sol run.
  if (cfg.sol.enabled) {
    std::string serr;
    m->_sol = MetalSolAttention::load(mc, /*bf16=*/true, &serr);
    if (!m->_sol) {
      if (mc->session() != nullptr) {
        mc->session()->log_normal(fmt(
            "MetalMiniMaxH3Transformer: sol_attn requested but {}", serr));
      }
      return nullptr;
    }
    if (mc->session() != nullptr) {
      mc->session()->log_normal(fmt(
          "MetalMiniMaxH3Transformer: Sol-Attn ON -- tau {:.2f}, {} "
          "threshold, layers {}+, local radius {}",
          (double)cfg.sol.tau, sol::threshold_name(cfg.sol.thresh),
          cfg.sol.dense_layers, cfg.sol.local_radius));
    }
  }

  // SPARK, on Sol's terms -- and never beside it: both would claim the
  // same attention.
  if (cfg.spark.enabled) {
    std::string serr;
    if (cfg.sol.enabled) {
      serr = "spark_attn and sol_attn are alternatives; choose one";
    } else {
      m->_spark = MetalSparkAttention::load(mc, /*bf16=*/true, &serr);
    }
    if (!m->_spark) {
      if (mc->session() != nullptr) {
        mc->session()->log_normal(fmt(
            "MetalMiniMaxH3Transformer: spark_attn requested but {}", serr));
      }
      return nullptr;
    }
    if (mc->session() != nullptr) {
      mc->session()->log_normal(fmt(
          "MetalMiniMaxH3Transformer: Spark-Attn ON -- top-k {:.3f}, "
          "reblock {}, reweight {}, layers {}+, from {} rows",
          (double)cfg.spark.topk_ratio, cfg.spark.reblock ? "on" : "off",
          cfg.spark.reweight ? "on" : "off", cfg.spark.dense_layers,
          cfg.spark.min_tokens));
    }
  }

  // SAGE, on the same terms as Sol above: a run that asked for it and
  // quietly got dense attention would be reported as a Sage run and its
  // numbers believed. The three-way answer (and the one case that is
  // NOT a failure) lives in load_for_model.
  {
    bool sage_fatal = false;
    m->_sage = MetalSageAttention::load_for_model(
        mc, /*bf16=*/true, cfg.sage, "MetalMiniMaxH3Transformer",
        &sage_fatal);
    if (sage_fatal) { return nullptr; }
    // Its int8 fragment exists only on the matrix-core flash entry.
    // load_for_model already reports a GPU with no matrix cores and returns
    // null; this is the other way to lack the entry -- matrix cores present
    // but the NAX flash library not loaded -- which would otherwise keep the
    // setting and run the dense kernel. Said, and dropped, as generate-image's
    // Qwen-Image does.
    if (m->_sage && !m->_attn_nax) {
      if (mc->session() != nullptr) {
        mc->session()->log_normal(fmt(
            "MetalMiniMaxH3Transformer: sage_attn is off -- the matrix-core "
            "flash entry is unavailable here, so attention runs the dense "
            "kernel"));
      }
      m->_sage.reset();
    }
    // The early steps run without the int8 P*V (sage_pv8_from_step), so
    // its buffers are built from the first prepare(): toggling it would
    // otherwise rebuild the scratch mid-denoise, a private free and
    // allocation of ~3 bytes a q/k/v element where nothing is lent.
    if (m->_sage) { m->_sage->reserve_pv8(cfg.sage.pv8); }
  }

  // The matrix-core path takes precedence and keeps the FF it has. See
  // the _fuse_ff comment in the header for why this is a refusal rather
  // than a second arm: folding the epilogue is exactly what matmul2d
  // cannot do, so fusing there costs the interleaved weight's bytes and
  // returns nothing. Both routes are decided by now, so this is the one
  // place that can see the conflict.
  if (m->_use_mma2) { m->_fuse_ff = false; }

  m->_video_patch = m->linear_(ws, "video_patch_proj", true, r);
  // No audio branch (MiniMax-H3-Image): neither audio tensor exists, and
  // a forward with audio rows is refused.
  if (cfg.audio) {
    m->_audio_patch = m->linear_(ws, "audio_patch_proj", true, r);
  }
  m->_cond_proj   = m->linear_(ws, "condition_proj", true, r);
  m->_final_norm  = m->weight_(ws, "final_layer.norm.weight", r);
  // Not on a rank, as its blocks' are not: a rank runs baked alone, and
  // the bake reads the projection from the checkpoint. Held, it was a
  // cached entry of the set, which the bake's reset of this member
  // could not free -- 57.8 MB a rank kept for the run that its plan
  // (tp_held_bytes) says it does not hold.
  // Pruned at load, the final layer's is folded with the blocks' below.
  // A rank prunes at load too (a training run's: no schedule to bake).
  // Not Flash's: its two-time embedding moves every step off any curve
  // fit to t alone, and its AdaLN reads 16 dims -- nothing to prune.
  const bool prune_at_load =
      cfg.prune_adaln && !cfg.pruned() && !cfg.flash;
  if (!cfg.pruned() && !cfg.tp.active() && !prune_at_load) {
    m->_final_adaln =
        m->linear_(ws, "final_layer.adaln_proj.linear", true, r);
  }
  m->_video_out   = m->linear_(ws, "final_layer.video_out", true, r);
  if (cfg.audio) {
    m->_audio_out = m->linear_(ws, "final_layer.audio_out", true, r);
  }
  m->_refiner_final_norm = m->weight_(ws, "token_refiner.final_norm.weight", r);
  if (m->_video_patch.empty() || (cfg.audio && m->_audio_patch.empty()) ||
      m->_cond_proj.empty() || m->_final_norm.empty() ||
      (m->_final_adaln.empty() && !cfg.pruned() && !cfg.tp.active() &&
       !prune_at_load) ||
      m->_video_out.empty() ||
      (cfg.audio && m->_audio_out.empty()) ||
      m->_refiner_final_norm.empty()) {
    return nullptr;
  }

  if (cfg.pruned()) {
    // ComfyUI's PRUNED form: the curve table to the host (time_embed_
    // reads points off it per forward) and every AdaLN projection held
    // AS STORED in the trunk -- 1.5 MB a block, read once, never
    // streamed; the kernel widens it exactly, as ComfyUI casts it to
    // f32 (h3_adaln_pruned_f16).
    WeightSet& tws = curve_ws ? *curve_ws : ws;
    if (!to_host_f32_(tws, mc, "adaln_t_table", m->_adaln_t_table) ||
        m->_adaln_t_table.size() !=
            (std::size_t)cfg.curve_grid * (std::size_t)cfg.time_dim) {
      if (mc->session() != nullptr) {
        mc->session()->error(
            fmt("MetalMiniMaxH3Transformer: the pruned DiT's adaln_t_table "
                "cannot be read"));
      }
      return nullptr;
    }
    const auto res = kept_residency_(m->_stream_blocks, m->_wire.on());
    auto held = [&](const std::string& nm, int D, PrunedAdaln& p) {
      const auto* wi = tws.src().info(nm + ".weight");
      const auto* bi = tws.src().info(nm + ".bias");
      if (wi == nullptr || bi == nullptr || wi->dtype != bi->dtype ||
          wi->shape.size() != 2 || wi->shape[0] != D ||
          wi->shape[1] != cfg.time_dim || bi->shape.size() != 1 ||
          bi->shape[0] != D) {
        return false;
      }
      p.dtype = wi->dtype == "F32"   ? 0
                : wi->dtype == "F16" ? 1
                : wi->dtype == "BF16" ? 2
                                      : -1;
      if (p.dtype < 0) { return false; }
      // The stock DiT's (Config::curve_from) COPIED whatever the hold: a
      // mapped view would wrap its whole shard for ~0.15 GB of AdaLN, and
      // could be neither wired nor parked.
      const auto r2 = curve_ws ? WeightSet::Residency::Copied : res;
      p.w = tws.tensor(nm + ".weight", mc, r2);
      p.b = tws.tensor(nm + ".bias", mc, r2);
      return !p.w.empty() && !p.b.empty();
    };
    m->_padaln.resize((std::size_t)cfg.n_layers);
    bool ok = held("final_layer.adaln_proj.linear", 2 * cfg.hidden,
                   m->_final_padaln);
    // By the RELEASE's index where the stock DiT is not this one's own
    // file (Config::curve_from): kept block i is its src_layer(i).
    for (int i = 0; ok && i < cfg.n_layers; ++i) {
      ok = held(blk_("blocks.", curve_ws ? cfg.src_layer(i) : i,
                     "adaln_proj.linear"),
                cfg.adaln_out(), m->_padaln[(std::size_t)i]);
    }
    if (ok && !m->_lib_regen.valid()) {
      m->_lib_regen = mc->load_library("minimax_h3_regenerate_bf16");
    }
    m->_fn_pruned_mod = m->_lib_regen.function("h3_adaln_pruned_f16");
    m->_fn_pruned_patch = m->_lib_regen.function("h3_adaln_patch_f32");
    m->_fn_pruned_res = m->_lib_regen.function("h3_adaln_pruned_res_f16");
    if (!ok || !m->_fn_pruned_mod.valid() || !m->_fn_pruned_patch.valid() ||
        !m->_fn_pruned_res.valid()) {
      if (mc->session() != nullptr) {
        mc->session()->error(fmt(
            "MetalMiniMaxH3Transformer: the pruned DiT's AdaLN projections "
            "{}", ok ? "cannot run: h3_adaln_pruned_f16 / _patch_f32 are "
                       "missing from this build"
                     : "are not [D, 8] F32 / F16 / BF16 pairs"));
      }
      return nullptr;
    }
  } else if (
      // The timestep MLP goes to the HOST in f32 -- see time_embed_.
      !to_host_f32_(ws, mc, "time_embedder.proj_in.weight", m->_time_in_w) ||
      !to_host_f32_(ws, mc, "time_embedder.proj_in.bias", m->_time_in_b) ||
      !to_host_f32_(ws, mc, "time_embedder.proj_out.weight", m->_time_out_w) ||
      !to_host_f32_(ws, mc, "time_embedder.proj_out.bias", m->_time_out_b)) {
    return nullptr;
  }
  // HYPERFLOW H3 FLASH (Config::flash): its endpoint embedder to the
  // host beside the base one, its gate, its grids -- the two-time blend
  // as a flow map the MODEL carries (two_time_active() always) -- and
  // its low-rank projections, resident before any block is read.
  if (cfg.flash && cfg.pruned()) {
    // pi-H3's time path (Config::curve_from): single-time, on the stock
    // curve; Flash's endpoint embedder and grids unused.
    std::string lerr;
    if (!m->load_lowrank_(ws, &lerr)) {
      if (mc->session() != nullptr) {
        mc->session()->error(fmt("MetalMiniMaxH3Transformer: HyperFlow H3 "
                                 "Flash: {}", lerr));
      }
      return nullptr;
    }
    if (mc->session() != nullptr) {
      mc->session()->info(fmt(
          "MetalMiniMaxH3Transformer: HyperFlow H3 Flash on the stock "
          "curve ('{}'): every block's AdaLN by its release index, "
          "single-time -- pi-H3's time path", cfg.curve_from));
    }
  } else if (cfg.flash) {
    auto ferr = [&](const std::string& why) {
      if (mc->session() != nullptr) {
        mc->session()->error(
            fmt("MetalMiniMaxH3Transformer: HyperFlow H3 Flash: {}", why));
      }
      return nullptr;
    };
    std::vector<float> gate;
    if (!to_host_f32_(ws, mc, "endpoint_time_embedder.proj_in.weight",
                      m->_end_in_w) ||
        !to_host_f32_(ws, mc, "endpoint_time_embedder.proj_in.bias",
                      m->_end_in_b) ||
        !to_host_f32_(ws, mc, "endpoint_time_embedder.proj_out.weight",
                      m->_end_out_w) ||
        !to_host_f32_(ws, mc, "endpoint_time_embedder.proj_out.bias",
                      m->_end_out_b) ||
        m->_end_in_w.size() != m->_time_in_w.size() ||
        m->_end_out_w.size() != m->_time_out_w.size()) {
      return ferr("its endpoint_time_embedder cannot be read, or is not "
                  "the shape of its time_embedder");
    }
    if (!to_host_f32_(ws, mc, "hyperflow_gate", gate) || gate.size() != 1) {
      return ferr("no readable hyperflow_gate");
    }
    // The raw grids the release samples (its model card, and
    // hyperflow_h3_flash/schedule.py's SIGMA_GRIDS): 4 for speed, 6 the
    // default, 8 for quality -- each `steps + 1` points, shifted by 12
    // (video) and 3 (audio) as every H3 schedule is. The file stores
    // the 6-step one already SHIFTED (`hyperflow_sigmas`), which the
    // table is checked against below.
    m->_flash_grids = {
        {4, {1.0f, 0.681872f, 0.205019f, 0.036496f, 0.0f}},
        {6, {1.0f, 0.825217f, 0.471725f, 0.147401f, 0.049626f, 0.015517f,
             0.0f}},
        {8, {1.0f, 0.931506f, 0.839236f, 0.703462f, 0.5f, 0.296538f,
             0.160764f, 0.068494f, 0.0f}},
    };
    std::vector<float> stored;
    if (ws.src().has("hyperflow_sigmas") &&
        to_host_f32_(ws, mc, "hyperflow_sigmas", stored)) {
      const std::vector<float>& g6 = m->_flash_grids[6];
      bool same = stored.size() == g6.size();
      for (std::size_t i = 0; same && i < g6.size(); ++i) {
        const double sg = g6[i];
        const double sh = 12.0 * sg / (1.0 + 11.0 * sg);
        same = std::abs(sh - (double)stored[i]) < 1e-5;
      }
      if (!same) {
        return ferr("its hyperflow_sigmas are not the release's 6-step grid "
                    "at video shift 12 -- another release, whose grids this "
                    "build does not know");
      }
    }
    m->_flow_builtin = true;
    m->_flow.gate = gate[0];
    m->_flow.sigmas = m->_flash_grids[6];
    m->_flow.video_shift = 12.0;
    m->_flow.audio_shift = 3.0;
    m->_flow.version = "hyperflow-h3-flash";
    m->_flow.slot = -1;
    std::string lerr;
    if (!m->load_lowrank_(ws, &lerr)) { return ferr(lerr); }
  }
  // rope.inv_freq is LOADED rather than recomputed from a theta. The
  // native config carries no rope_theta at all, so recomputing it would
  // mean guessing the base -- and a wrong base is a wrong model that
  // still produces smooth video.
  //
  // The diffusers layout has no such tensor and states the base instead
  // (`rope_theta`, config_from_json), so there it is computed -- in f32,
  // as 1 / theta^(2i / (2 * rope_freq_dim)), which reproduces the native
  // table BIT FOR BIT (checked against the Comfy-Org file; a double
  // evaluation rounds 4 of the 16 entries differently). A Draw Things
  // `.ckpt` carries no table either and runs on the architecture's base,
  // the diffusers config's 10000.
  // PRUNE AT LOAD (Config::prune_adaln): before any block loads, so the
  // blocks are read without their AdaLN. Where it cannot be done the
  // released form is kept, said.
  if (prune_at_load) {
    std::string perr;
    if (!m->prune_adaln_at_load_(ws, &perr)) {
      if (mc->session() != nullptr) {
        mc->session()->warn(fmt(
            "MetalMiniMaxH3Transformer: the AdaLN cannot be pruned at load "
            "({}); the released projections are kept", perr));
      }
      m->_final_adaln =
          m->linear_(ws, "final_layer.adaln_proj.linear", true, r);
      if (m->_final_adaln.empty()) { return nullptr; }
    }
  }
  const bool dt_ckpt =
      lower_(std::filesystem::path(ws.dir()).extension().string()) ==
      ".ckpt";
  if (ws.src().has("rope.inv_freq")) {
    if (!to_host_f32_(ws, mc, "rope.inv_freq", m->_inv_freq) ||
        (int)m->_inv_freq.size() != cfg.rope_freq_dim) {
      return nullptr;
    }
  } else if ((ws.src().has("blocks.0.attn.qkv_proj.q.weight") || dt_ckpt) &&
             cfg.rope_theta > 0.0f && cfg.rope_freq_dim > 0) {
    m->_inv_freq.resize((std::size_t)cfg.rope_freq_dim);
    const float dim = (float)(2 * cfg.rope_freq_dim);
    for (int i = 0; i < cfg.rope_freq_dim; ++i) {
      m->_inv_freq[(std::size_t)i] =
          1.0f / std::pow(cfg.rope_theta, (float)(2 * i) / dim);
    }
  } else {
    return nullptr;
  }

  m->_refiner.resize((std::size_t)cfg.n_refiner);
  for (int i = 0; i < cfg.n_refiner; ++i) {
    if (!m->load_block_(ws, blk_("token_refiner.blocks.", i, ""),
                        m->_refiner[(std::size_t)i], /*main=*/false,
                        /*with_adaln=*/false, r)) {
      return nullptr;
    }
  }
  // WHETHER THIS MODEL'S PAGES GO IN THE WIRED POOL.
  //
  // Restored here after the prefix retirement deleted it by accident:
  // the assignment lived inside the block that sized the pinned prefix,
  // that block went, and the five places that READ these two fields
  // stayed. The effect was silent and total -- the pool flag was
  // false-initialised, so wire_fixed_() never ran, no block was ever
  // wired, and the only visible trace was "wire budget 0 MB" in the
  // residency probe line.
  //
  // From the MANAGER now rather than from this model's own percentage.
  // The old form asked what share of RAM one DiT could wire, which is
  // the per-model budget the pool exists to replace: a ceiling each
  // model guesses separately never adds up to the box. The pool is the
  // one accounting, and wire_into_pool() is what enforces it -- this
  // flag only says whether to ask.
  m->_wire.open(mc);
  // The 50 main blocks: held from the load (the VPIPE_PRELOAD test A/B),
  // or streamed -- forward() reading each block as it needs it and
  // residency keeping what the box allows; a rank's, its share.
  if (!stream_blocks) {
    m->_blocks.resize((std::size_t)cfg.n_layers);
    for (int i = 0; i < cfg.n_layers; ++i) {
      // A rank's blocks keep no AdaLN: the bake reads it from the
      // checkpoint (minimax-h3-denoise requires the bake of a rank), and
      // holding it would be 39% of the whole checkpoint on every rank.
      if (!m->load_block_(ws, blk_("blocks.", i, ""),
                          m->_blocks[(std::size_t)i], /*main=*/true,
                          /*with_adaln=*/!cfg.tp.active(), r)) {
        return nullptr;
      }
    }
    // NOT WIRED HERE, AND NOT BECAUSE IT CANNOT BE.
    //
    // With the pool on these blocks are Copied (kept_residency_), so
    // they are cached entries of the weight set -- which means
    // wire_fixed_() already reaches them through for_each_weight(), and
    // it runs on the first forward where the SCRATCH exists. That
    // ordering is the reason to leave it there: the scratch goes into
    // the pool first, then the trunk and the blocks, so a pool that
    // runs out runs out on the blocks, which are the half a forward can
    // proceed without.
    //
    // Wiring them here instead inverts exactly that. MEASURED when this
    // was tried at the load site: 4315 MB of blocks wired, the pool
    // collapsed on the first refusal, and NOTHING was left for the
    // trunk and the scratch -- against ~17 GB wired and both protected
    // when the forward does it.
  } else {
    // No prefix: growth fills these as the box allows. See the note on
    // load() -- a fraction of total RAM decided before the run cannot
    // see the machine, and BlockResidency measures instead.
    m->_blocks.resize((std::size_t)cfg.n_layers);
  }
  // Slots bind in the order given and keep it: `lora_scale(0)` is the
  // first adapter the caller named, whatever it turned out to be.
  for (const LoraSpec& sp : loras) {
    if (sp.path.empty()) { continue; }
    if ((int)m->_lora.size() >= kMaxLoraSlots) {
      if (mc->session() != nullptr) {
        mc->session()->warn(fmt(
            "MetalMiniMaxH3Transformer: {} adapters given, {} slots -- "
            "'{}' is IGNORED", loras.size(), kMaxLoraSlots, sp.path));
      }
      break;
    }
    LoraSlot slot;
    std::string lerr;
    if (!m->bind_lora_(sp, slot, &lerr) ||
        (cfg.tp.active() && !m->tp_cut_lora_(slot, &lerr))) {
      if (mc->session() != nullptr) { mc->session()->error(fmt("{}", lerr)); }
      return nullptr;
    }
    // Each slot owns its own rows of the [seq, rank] scratch, so two
    // adapters' first GEMMs do not have to be ordered against each
    // other's second.
    slot.rank_prefix = m->_lora_rank_total;
    m->_lora_rank_total += slot.max_rank;
    // A flow-map adapter REPLACES the timestep embedding rather than
    // adding to it, so two of them have no meaning together -- the
    // second would blend an endpoint embedder trained against a
    // different one. Refused rather than resolved by order.
    if (slot.two_time) {
      // Flash under the stock pruned curve (Config::curve_from) runs
      // single-time, pi-H3's time path: Flash's own endpoint embedder is
      // not read there, and another's has nothing to blend against.
      if (cfg.flash && !m->_flow_builtin) {
        if (mc->session() != nullptr) {
          mc->session()->error(fmt(
              "MetalMiniMaxH3Transformer: '{}' is a flow-map (two-time) "
              "adapter, and HyperFlow H3 Flash on the stock pruned curve "
              "(curve_dit) runs single-time", sp.path));
        }
        return nullptr;
      }
      if (m->_flow_builtin) {
        if (mc->session() != nullptr) {
          mc->session()->error(fmt(
              "MetalMiniMaxH3Transformer: '{}' is a flow-map (two-time) "
              "adapter, and this DiT ({}) already blends two times of its "
              "own", sp.path, m->_flow.version));
        }
        return nullptr;
      }
      if (m->_flow.slot >= 0) {
        if (mc->session() != nullptr) {
          mc->session()->error(fmt(
              "MetalMiniMaxH3Transformer: '{}' is a second flow-map "
              "(two-time) adapter; slot {} already carries one, and two "
              "cannot share the timestep embedding", sp.path,
              m->_flow.slot));
        }
        return nullptr;
      }
      m->_flow = slot.flow;
      m->_flow.slot = (int)m->_lora.size();
    }
    // A sampling contract names THE sampler, so two of them -- or one
    // beside a flow-map adapter, which names its own grid -- cannot both
    // hold. And the adapter was trained on one of the two DiTs: a FL2VA
    // adapter on the Ref2VA weights is a different model that runs.
    if (slot.has_contract) {
      const SamplingContract& sc = slot.contract;
      std::string why;
      if (m->_contract.slot >= 0) {
        why = fmt("slot {} already states a sampling contract",
                  m->_contract.slot)();
      } else if (m->_flow.slot >= 0) {
        why = fmt("slot {} is a flow-map adapter, which names its own "
                  "grid", m->_flow.slot)();
      } else if (m->_flow_builtin) {
        why = fmt("this DiT ({}) samples its own grids",
                  m->_flow.version)();
      } else {
        const std::string want = contract_partition(sc);
        if (!want.empty() && !cfg.partition.empty() &&
            want != cfg.partition) {
          why = fmt("it was trained on the {} DiT (`{}`) and this is the "
                    "{} one", want, sc.trunk, cfg.partition)();
        }
      }
      if (!why.empty()) {
        if (mc->session() != nullptr) {
          mc->session()->error(fmt(
              "MetalMiniMaxH3Transformer: '{}' ({}) is refused: {}",
              sp.path, sc.release, why));
        }
        return nullptr;
      }
      m->_contract = sc;
      m->_contract.slot = (int)m->_lora.size();
      if (mc->session() != nullptr) {
        mc->session()->info(fmt(
            "MetalMiniMaxH3Transformer: '{}' states a sampling contract "
            "({}): {} steps on its own grid{}, {}, shifts {:.4g}/{:.4g}{}",
            sp.path, sc.release.empty() ? "unnamed" : sc.release,
            (int)sc.sigmas.size() - 1,
            sc.split > 0
                ? fmt(" in TWO stages ({} at the draft's size, the rest "
                      "refining it upscaled)", sc.split)()
                : std::string(),
            sc.renoise ? "fresh noise each step" : "Euler",
            sc.video_shift, sc.audio_shift,
            sc.bf16_conditioning ? ", keyframes rounded to bf16" : ""));
      }
    }
    m->_lora.push_back(std::move(slot));
  }
  // PRUNED: the scratch a patched projection is built in (pruned_mod_),
  // the widest of a block's and the final layer's [D * 8 + D] in f32.
  if (m->_cfg.pruned()) {
    bool deltas = false;
    for (const LoraSlot& sl : m->_lora) {
      deltas = deltas || !sl.pdelta_final.empty() || !sl.pset_final.empty();
      for (const SharedBuffer& d : sl.pdelta) { deltas = deltas || !d.empty(); }
      for (const SharedBuffer& d : sl.pset) { deltas = deltas || !d.empty(); }
    }
    if (deltas) {
      const std::size_t D =
          (std::size_t)std::max(cfg.adaln_out(), 2 * cfg.hidden);
      m->_padaln_patch = mc->make_shared_buffer(
          D * (std::size_t)(cfg.time_dim + 1) * 4);
      if (m->_padaln_patch.empty()) { return nullptr; }
    }
  }
  // A streamed DiT's adapter factors stream with their blocks.
  if (stream_blocks) { (void)m->spill_lora_(); }
  // The ff scratch can only shrink when NOTHING can present an unfused
  // fc1: streaming can, at any step, and so can a block whose interleave
  // failed to allocate. Asked of the blocks that exist rather than
  // assumed from `_fuse_ff`, because the interleave is allowed to fail.
  m->_ff_needs_wide = !m->_fuse_ff || stream_blocks;
  if (!m->_ff_needs_wide) {
    for (const Block& b : m->_refiner) {
      if (!b.fc1.gu_inter) { m->_ff_needs_wide = true; }
    }
    for (const Block& b : m->_blocks) {
      if (!b.fc1.gu_inter) { m->_ff_needs_wide = true; }
    }
  }
  if (mc->session() != nullptr) {
    mc->session()->log_debug(
        fmt("MetalMiniMaxH3Transformer: {} blocks + {} refiner, hidden {}, "
            "attn inner {}, {}{}",
            cfg.n_layers, cfg.n_refiner, cfg.hidden, cfg.inner(),
            m->_quant_bits > 0
                ? fmt("w{} g{}", m->_quant_bits, m->_quant_group)()
                : std::string("bf16"),
            m->_fuse_ff
                ? fmt(", fused SwiGLU FF ({} ff scratch)",
                      m->_ff_needs_wide ? "wide" : "narrow")()
                : std::string()));
  }
  return m;
}

std::vector<int>
MetalMiniMaxH3Transformer::tune_prune_survivors(
    const std::vector<double>& warm, double keep)
{
  std::vector<int> live;
  const std::size_t n = warm.size();
  // A warm pass that failed to time is not evidence. Neither is a field
  // of two, where there is nothing to prune down to.
  bool timed = n > 2;
  for (double t : warm) { timed = timed && t > 0.0; }
  if (!timed) {
    for (std::size_t i = 0; i < n; ++i) { live.push_back((int)i); }
    return live;
  }
  // Fastest and second-fastest. BOTH start at infinity, so that a list
  // already in ascending order still finds a real second -- seeded from
  // warm[0] it would not, and {1, 2, 3} would keep one arm instead of
  // the two this rule promises.
  double lo = std::numeric_limits<double>::infinity(), lo2 = lo;
  for (double t : warm) {
    if (t < lo)       { lo2 = lo; lo = t; }
    else if (t < lo2) { lo2 = t; }
  }
  for (std::size_t i = 0; i < n; ++i) {
    // The two fastest unconditionally, then anything the warm pass puts
    // within `keep` of the leader.
    if (warm[i] <= lo2 || lo >= keep * warm[i]) { live.push_back((int)i); }
  }
  return live;
}

void
MetalMiniMaxH3Transformer::set_fused_attention(int mask)
{
  // Bits the build cannot honour are dropped rather than faked, so an
  // A/B that reads fused_attention() back sees which arm it ran.
  int want = 0;
  if (_steel_ok) {
    want = mask & kFusedAttnOut;
    if ((mask & kFusedAttnQkv) != 0 && _fn_rope_ip.valid()) {
      want |= kFusedAttnQkv;
    }
  }
  _fused_attn = want;
  // The cached AttnParams may describe another layout now. The pipeline
  // states do not depend on the layout and are left alone.
}

void
MetalMiniMaxH3Transformer::set_qmm_tile(int cap)
{
  const int built = (_fn_qmm4_bm128.valid() && _fn_qmm8_bm128.valid()) ? 2
                    : (_fn_qmm4_bm64.valid() && _fn_qmm8_bm64.valid()) ? 1
                                                                       : 0;
  if (cap < 0) { cap = 0; }
  _qmm_tile = std::min(cap, built);
  // Setting the cap by hand means the caller is driving the choice --
  // an in-process A/B, or a bisect. Stop tuning for this model's life
  // and drop what was already measured, or the tuned answer would keep
  // overriding the cap and every arm of the A/B would run the same
  // kernel while appearing to test three.
  _qmm_manual = true;
  _qmm_tuned.clear();
  _qmm_tuning_desc.clear();
}

void
MetalMiniMaxH3Transformer::set_gemm_route(GemmRoute r)
{
  _forced_route = r;
  // kAuto hands the choice back to the tuner; anything else is the caller
  // driving, for the same reason and with the same consequence as
  // set_qmm_tile -- see the note there, and the header.
  _qmm_manual = (r != GemmRoute::kAuto);
  _qmm_tuned.clear();
  _qmm_tuning_desc.clear();
}

// One quantized GEMM at an EXPLICIT tile height. Split out of gemm_ so
// the autotuner can time the very dispatch the forward will run --
// benching an approximation of it is how a tuner ends up confidently
// picking the wrong kernel.
void
MetalMiniMaxH3Transformer::qmm_dispatch_(ComputeEncoder& enc,
                                         const SharedBuffer& x,
                                         std::size_t x_off, const Linear& l,
                                         const SharedBuffer& y,
                                         std::size_t y_off,
                                         int M, int N, int K, int bm)
{
  enc.set_function(
      l.bits == 8
          ? (bm == 128 ? _fn_qmm8_bm128 : bm == 64 ? _fn_qmm8_bm64 : _fn_qmm8)
          : (bm == 128 ? _fn_qmm4_bm128 : bm == 64 ? _fn_qmm4_bm64
                                                   : _fn_qmm4));
  enc.set_buffer(0, l.codes);
  enc.set_buffer(1, l.scales);
  enc.set_buffer(2, l.qbias);
  enc.set_buffer(3, x, x_off * 2);
  enc.set_buffer(4, y, y_off * 2);
  enc.set_constant(5, K);
  enc.set_constant(6, N);
  enc.set_constant(7, M);
  const unsigned tgz = (bm == 128) ? 4u : 2u;
  enc.dispatch({(unsigned)(((N + 31) / 32) * 32),
                (unsigned)(((M + bm - 1) / bm) * 2), tgz}, {32, 2, tgz});
}

// The tile height for one quantized GEMM.
//
// MEASURED (M4 Pro, w4g64, alternating the tiles inside one process --
// across processes this box has ~4-5% of thermal spread, which is wider
// than the effect):
//
//     rows     BM32      BM64      BM128
//     4282    1.000x    1.049x     1.050x
//     9382    1.000x    1.042x     0.991x
//
// So BM64 is the win, and BM128 is a LOSS at the model's own geometry --
// slower than the shortest tile. A staircase that reached for BM128 at
// M >= 8192 (which is what shipped, copied from the Wan DiT's shape)
// therefore cost ~5% at exactly the size this model is built for. That
// is the argument for measuring rather than legislating: the crossover
// is a property of the machine and of the (N, K) of each projection, and
// nothing about the checkpoint predicts it.
//
// `tune_qmm_` fills _qmm_tuned for the sequence length actually running;
// until it has (or when it is disabled, or the shape is not one it
// tuned) this falls back to the measured staircase.
//
// On M5 the candidate list also carries the matrix-core tiles, and the
// same argument applies with more force: NOTHING in this file knows where
// dequant-once + matmul2d overtakes the steel quantized GEMM, because it
// depends on M, on (N, K), and on a GPU generation this code predates.
const char*
MetalMiniMaxH3Transformer::route_name_(GemmRoute r)
{
  switch (r) {
    case GemmRoute::kSteelBm32:     return "bm32";
    case GemmRoute::kSteelBm64:     return "bm64";
    case GemmRoute::kSteelBm128:    return "bm128";
    case GemmRoute::kMma128:        return "mma128";
    case GemmRoute::kMma128x256:    return "mma128x256";
    case GemmRoute::kMma128x256Tn2: return "mma128x256tn2";
    case GemmRoute::kAuto:          break;
  }
  return "auto";
}

bool
MetalMiniMaxH3Transformer::route_ok_(GemmRoute r, int M, int N, int K) const
{
  switch (r) {
    case GemmRoute::kSteelBm32:
      return true;
    case GemmRoute::kSteelBm64:
      return _qmm_tile >= 1;
    case GemmRoute::kSteelBm128:
      return _qmm_tile >= 2;
    case GemmRoute::kMma128:
    case GemmRoute::kMma128x256:
    case GemmRoute::kMma128x256Tn2: {
      // N >= 16 keeps a degenerate projector off a 128-wide tile; M is the
      // real gate, since the dequant pass is paid whatever M is.
      if (!_use_mma2 || M < _mma_min_m || N < 16) { return false; }
      // The dequant kernel's contract, which nothing else checks: it walks
      // one thread per packed u32 word (K/8 words per row at w4, K/4 at w8)
      // and reads one scale per group, so a K that is not a whole number of
      // both would silently under-write the tail of every row. Every H3
      // projection is a multiple of 64, so this never fires today -- it is
      // here so that a future checkpoint with an odd width falls back to
      // steel instead of producing quiet garbage.
      if (_quant_bits > 0) {
        const int per_word = (_quant_bits == 8) ? 4 : 8;
        if (K % per_word != 0 || K % _quant_group != 0) { return false; }
      }
      // The dequant writes a full [N, K] bf16 weight. At the released
      // config the widest is fc1 (28672 x 5376 = 308 MB) -- worth knowing
      // on a 16 GB box, and the reason the scratch is grown once and kept
      // rather than sized per projection.
      if (r == GemmRoute::kMma128x256Tn2) { return _fn_dense_mma_tn2.valid(); }
      return true;
    }
    case GemmRoute::kAuto:
      break;
  }
  return false;
}

MetalMiniMaxH3Transformer::GemmRoute
MetalMiniMaxH3Transformer::gemm_route_(int M, int N, int K) const
{
  if (_forced_route != GemmRoute::kAuto) {
    // A forced route that cannot run this shape falls back rather than
    // failing, so a bench can ask for mma unconditionally and still get a
    // correct (if slower) answer on an M4.
    if (route_ok_(_forced_route, M, N, K)) { return _forced_route; }
  } else {
    const int key = tune_row_key(M);
    for (const QmmTuneSet& set : _qmm_tuned) {
      if (set.m != key) { continue; }
      for (const QmmTune& t : set.shapes) {
        if (t.N == N && t.K == K && route_ok_(t.route, M, N, K)) {
          return t.route;
        }
      }
      break;
    }
  }
  // Untuned fallback (VPIPE_H3_NO_QMM_AUTOTUNE, or a shape the tuner did
  // not cover). MEASURED on M5 at this model's four real shapes, w4, over
  // a 602..19008 row ladder -- minimax_h3_blocks.gemm_route_sweep, arms
  // interleaved and all warmed before any is timed:
  //
  //   * matmul2d beats steel by 1.7-4.0x at EVERY shape and EVERY row
  //     count. Steel sits flat at 2.2-3.5 TFLOP/s whichever tile it uses
  //     (bm64 is 1.0-1.19x bm32, bm128 never wins), so on this GPU the
  //     steel tile that the M4 tuner argues about is a rounding error next
  //     to the question of whether to use the matrix units at all.
  //   * fc2 (N=5376, K=14336) is the one shape with a structural tile
  //     answer: the narrow 128x128 tile collapses to 1.70-2.71x where the
  //     wide one holds 2.36-3.40x. That is the deep-K/narrow-N cliff the
  //     Krea-2, Boogu and OptiQ audits all hit, and it reproduced in both
  //     runs at every row count. Hence the K-only wide-tile rule, which is
  //     shared with the LM families (kMmaDeepK).
  //
  // What is NOT decided here is which mma tile wins for the other three
  // shapes. Between two runs of the same sweep the winner changed and the
  // absolute rates moved 14-17% -- the tn2 tile led every shape at 9382
  // rows in the short run and lost three of four in the long one, which
  // heated the box. Those tiles are within ~5-10% of each other, i.e.
  // inside this machine's power-budget spread, so a constant fitted to
  // either run would be fitted to noise. The tuner picks among them at the
  // sequence actually running, which is the only place that comparison is
  // fair; the fallback just takes the shape-driven answer and stops.
  //
  // The tn2 tile is deliberately never GUESSED: its win is shape-specific
  // and it is the one tile that can address a sub-tile past N (safe now --
  // dense_gemm_mma_impl guards it -- but not something to reach for blind).
  if (route_ok_(GemmRoute::kMma128, M, N, K)) {
    return mma_use_wide_tile(N, K) ? GemmRoute::kMma128x256
                                   : GemmRoute::kMma128;
  }
  if (_qmm_tile >= 1 && M >= 4096) { return GemmRoute::kSteelBm64; }
  return GemmRoute::kSteelBm32;
}

// One projection through `route`, WITHOUT the bias: neither the steel qmm
// nor the dense matmul2d tiles have a bias epilogue, so gemm_ adds it as a
// separate row-broadcast pass. (The plain dense GEMM does have one, and is
// the only arm that applies it here.)
//
// This is the single dispatcher for all four combinations of
// dense/quantized weight and steel/matmul2d route, and the autotune calls
// it too -- so what the tuner measures is by construction what the forward
// runs.
void
MetalMiniMaxH3Transformer::gemm_route_dispatch_(
    ComputeEncoder& enc, const SharedBuffer& x, std::size_t x_off,
    const Linear& l, const SharedBuffer& y, std::size_t y_off,
    int M, int N, int K, GemmRoute route, const LoraFactors* lora,
    bool* lora_folded, std::size_t lora_off)
{
  if (gemm_mma_(enc, x, x_off, l, y, y_off, M, N, K, route, lora,
                lora_folded, lora_off)) {
    return;
  }
  if (l.quantized) {
    const int bm = (route == GemmRoute::kSteelBm128) ? 128
                 : (route == GemmRoute::kSteelBm64)  ? 64
                                                     : 32;
    qmm_dispatch_(enc, x, x_off, l, y, y_off, M, N, K, bm);
    return;
  }
  // Dense weight on a non-matmul2d route. has_bias stays 0 for the same
  // reason the other arms have none: the caller owns the bias, so all four
  // combinations reach gemm_'s single bias pass.
  enc.set_function(_fn_gemm);
  enc.set_buffer(0, x, x_off * 2);
  enc.set_buffer(1, l.w);
  enc.set_buffer(2, l.w);
  enc.set_buffer(3, y, y_off * 2);
  enc.set_constant(4, K);
  enc.set_constant(5, N);
  enc.set_constant(6, M);
  enc.set_constant(7, 0);
  enc.dispatch({(unsigned)(((N + 31) / 32) * 32),
                (unsigned)(((M + 63) / 64) * 2), 2}, {32, 2, 2});
}

// Dequant-once into _w_deq, then one dense matmul2d tile.
//
// The scratch is SHARED across a block's projections and reused across
// blocks. That is safe because the dequant/matmul pairs are encoded in
// order into one command stream and Metal's hazard tracking serializes a
// write-after-read on the same buffer -- each matmul reads _w_deq before
// the next dequant overwrites it. It is also the only affordable choice:
// a per-projection scratch would be ~850 MB of the four shapes at once.
bool
MetalMiniMaxH3Transformer::gemm_mma_(ComputeEncoder& enc, const SharedBuffer& x,
                                     std::size_t x_off, const Linear& l,
                                     const SharedBuffer& y, std::size_t y_off,
                                     int M, int N, int K, GemmRoute route,
                                     const LoraFactors* lora,
                                     bool* lora_folded, std::size_t lora_off)
{
  // Only the mma routes belong here, and this test has to come FIRST.
  // route_ok_ answers "can this route run this shape", and for a STEEL
  // route the answer is always yes -- so guarding with route_ok_ alone
  // let every steel route fall into the matrix-core path and run the
  // 128x128 tile anyway. Two consequences, both silent because the two
  // paths agree numerically: the steel arms of the autotune measured mma
  // (so the tuner compared one kernel against itself), and a tiny GEMM
  // took the mma path regardless of _mma_min_m -- the M=2 AdaLN
  // projection dequantized 520 MB to multiply two rows. Caught by
  // scratch_estimate_matches_allocation, which noticed the dequant
  // scratch existing at a geometry where it should not.
  if (route != GemmRoute::kMma128 && route != GemmRoute::kMma128x256 &&
      route != GemmRoute::kMma128x256Tn2) {
    return false;
  }
  if (!route_ok_(route, M, N, K)) { return false; }
  // Accelerated mode, NATIVE: the int8 activation against the checkpoint's
  // own codes, before any dequant exists. A shape it declines falls
  // through to the dequant + requant form below, nothing encoded.
  if (_i8 && !_i8_hold && l.quantized && _quant_group == 64 &&
      _i8->gemm_affine(enc, x, x_off, l.codes, l.scales, l.qbias, l.bits, y,
                       y_off, M, N, K)) {
    return true;
  }
  const SharedBuffer* wdense = nullptr;
  if (l.quantized) {
    const metal_compute::ComputeFunction& dq =
        (l.bits == 8) ? _fn_dequant8 : _fn_dequant4;
    if (!dq.valid()) { return false; }
    const std::size_t need = (std::size_t)N * (std::size_t)K * 2;
    if (_w_deq.empty() || _w_deq.byte_size() < need) {
      _w_deq = _mc->make_shared_buffer(need);
      if (_w_deq.empty()) { return false; }   // stay on steel
    }
    // One thread per packed u32 word: w4 packs 8 nibbles per word (K/8
    // words per row), w8 packs 4 bytes (K/4).
    enc.set_function(dq);
    enc.set_buffer(0, l.codes);
    enc.set_buffer(1, l.scales);
    enc.set_buffer(2, l.qbias);
    enc.set_buffer(3, _w_deq);
    enc.set_constant(4, K);
    enc.set_constant(5, N);
    const unsigned words = (unsigned)(l.bits == 8 ? (K / 4) : (K / 8));
    enc.dispatch({words, (unsigned)N, 1}, {64, 1, 1});
    wdense = &_w_deq;
  } else {
    wdense = &l.w;
  }
  // Accelerated mode: int8 activations x int8 weight, quantized per call.
  // Takes the same dense weight the matmul2d tile would have read, so it
  // sits after the dequant and before the tile choice; a shape it does not
  // accept falls through to bf16 with nothing encoded.
  if (_i8 && !_i8_hold &&
      _i8->gemm(enc, x, x_off, *wdense, y, y_off, M, N, K)) {
    return true;
  }
  // Deep contraction (fc2, K = ffn): split it across planes and fold. Same
  // dense weight, so it sits beside the i8 arm and before the single-op
  // tile; declines on every other projection here, whose K is hidden or
  // inner and far short of the floor.
  if (_splitk.encode(_mc, enc, x, *wdense, y, K, N, M, x_off, y_off)) {
    return true;
  }
  // The adapter's second factor, folded into this tile. Deliberately the
  // LAST thing tried: i8 and split-K are worth more on the BASE than the
  // fold is worth on the delta (1.35x and ~2x against a delta that is a
  // few percent of the projection), so a shape either of them accepts
  // keeps them and pays for a separate second GEMM. Only the two plain
  // tiles have a fused twin -- tn2's software TN grid would need the
  // delta sliced per sub-tile, and split-K would have to add it to
  // exactly one plane.
  //
  // The K CEILING is not caution, it is a measured cliff. Carrying a
  // second contraction in the tile costs something that scales with the
  // BASE contraction's depth, not with the delta's -- which is not where
  // one would look for it, since the delta is 64 deep either way.
  // MEASURED at 9382 rows, rank 64, ms added to the projection by the
  // adapter's second GEMM (minimax_h3_blocks.lora_fused_rate):
  //
  //   qkv  N=21504 K= 5376   separate +7.62   fused +3.46   (2.2x)
  //   fc1  N=28672 K= 5376   separate +10.31  fused +3.21   (3.2x)
  //   o    N= 5376 K= 7168   separate +2.15   fused free
  //   fc2  N= 5376 K=14336   separate +0.59   fused +56.17  (a 39% LOSS
  //                                                    on the projection)
  //
  // fc2 also happens to be split-K's shape, so in the tuned model the
  // fold never reaches it -- but "another rule gets there first" is not a
  // guarantee, and split-K declines below its own row floor. So the gate
  // is explicit. 8192 sits just past the deepest K measured GOOD rather
  // than midway to the bad one, because the two sides are not
  // symmetrical: declining a fold costs a few ms, taking a bad one costs
  // 39% of a projection. Where it actually crosses between 7168 and
  // 14336 is unmeasured; VPIPE_H3_LORA_FUSE_MAX_K re-probes it.
  if (lora != nullptr && lora_folded != nullptr && !_lora_fuse_off &&
      K <= _lora_fuse_max_k &&
      (route == GemmRoute::kMma128 || route == GemmRoute::kMma128x256)) {
    const bool wide = route == GemmRoute::kMma128x256;
    const metal_compute::ComputeFunction* ff =
        wide ? &_fn_lora_fused256 : &_fn_lora_fused128;
    // A banded pair needs the banded tile, and the BASE's tile width is
    // fixed by the route -- so where it would straddle a part's group
    // (256 wide over q/k/v grouped per 128-wide head) there is no fold
    // and the second GEMM runs on its own, as for any other decline.
    if (lora->banded()) {
      ff = wide ? &_fn_lora_fused256_band : &_fn_lora_fused128_band;
      if (lora->group % (wide ? 256 : 128) != 0) { ff = nullptr; }
    }
    if (ff != nullptr && ff->valid()) {
      const int FRN = (route == GemmRoute::kMma128x256) ? 256 : 128;
      enc.set_function(*ff);
      enc.set_buffer(0, x, x_off * 2);
      enc.set_buffer(1, *wdense);
      enc.set_buffer(2, *wdense);    // bias slot, unread (has_bias = 0)
      enc.set_buffer(3, y, y_off * 2);
      enc.set_constant(4, K);
      enc.set_constant(5, N);
      enc.set_constant(6, M);
      enc.set_constant(7, 0);
      enc.set_buffer(8, _s.lora, lora_off * 2);
      enc.set_buffer(9, lora->b);
      enc.set_constant(10, lora->b_rank());
      if (lora->banded()) {
        enc.set_constant(11, lora->rank);
        enc.set_constant(12, lora->group);
        enc.set_constant(13, lora->parts);
      }
      enc.dispatch({(unsigned)(((N + FRN - 1) / FRN) * 256),
                    (unsigned)((M + 127) / 128), 1}, {256, 1, 1});
      // The adapter's second GEMM, run inside this tile: counted as
      // lora_gemm_b_ counts it, which the caller now skips.
      _flops.gemm(M, N, lora->b_rank());
      *lora_folded = true;
      return true;
    }
  }
  // RN is the N-region one threadgroup owns (TN*BN), which is what the
  // grid divides N by -- 512 for the tn2 tile, else BN.
  int RN = 128;
  const metal_compute::ComputeFunction* fn = &_fn_dense_mma;
  if (route == GemmRoute::kMma128x256) {
    fn = &_fn_dense_mma_deep; RN = 256;
  } else if (route == GemmRoute::kMma128x256Tn2) {
    fn = &_fn_dense_mma_tn2; RN = 512;
  }
  enc.set_function(*fn);
  enc.set_buffer(0, x, x_off * 2);
  enc.set_buffer(1, *wdense);
  enc.set_buffer(2, *wdense);      // bias slot, unread (has_bias = 0)
  enc.set_buffer(3, y, y_off * 2);
  enc.set_constant(4, K);
  enc.set_constant(5, N);
  enc.set_constant(6, M);
  enc.set_constant(7, 0);
  enc.dispatch({(unsigned)(((N + RN - 1) / RN) * 256),
                (unsigned)((M + 127) / 128), 1}, {256, 1, 1});
  return true;
}

std::string
MetalMiniMaxH3Transformer::qmm_tuning() const
{
  return _qmm_tuning_desc;
}

void
MetalMiniMaxH3Transformer::dispatch_row_bands_(ComputeEncoder& enc,
                                               const SharedBuffer& x,
                                               std::size_t x_off,
                                               const Linear& l,
                                               const SharedBuffer& y,
                                               std::size_t y_off, int M,
                                               int N, int K, GemmRoute route)
{
  // An FP8 weight is timed the way the forward runs it: widened once,
  // then the tile. Measuring the codes as a dense operand would read
  // an empty `w`.
  Linear fv;
  const Linear* wl = fp8_dense_(enc, l, fv, N, K);
  if (wl == nullptr) { return; }
  const int band = mma_row_band(N, K);
  for (int m0 = 0; m0 < M; m0 += band) {
    gemm_route_dispatch_(enc, x, x_off + (std::size_t)m0 * K, *wl, y,
                         y_off + (std::size_t)m0 * N,
                         std::min(band, M - m0), N, K, route, nullptr,
                         nullptr);
  }
}

int
MetalMiniMaxH3Transformer::mma_row_band(int N, int K)
{
  static const int kForced = [] {
    const char* e = std::getenv("VPIPE_H3_MMA_ROW_BAND");
    return e != nullptr ? std::atoi(e) : 0;
  }();
  if (kForced > 0) { return kForced; }
  // The rule itself is shared: the Wan VAE reaches the same line from the
  // other side (a fixed row cap that bounds its destination and not its
  // 27-tap im2col source), and two families disagreeing about where 2^31
  // is would be one of them silently wrong.
  return ::vpipe::genai::mma_row_band(N, K);
}

void
MetalMiniMaxH3Transformer::gemm_(ComputeEncoder& enc, const SharedBuffer& x,
                                 std::size_t x_off, const Linear& l,
                                 const SharedBuffer& y, std::size_t y_off,
                                 int M, int N, int K, const LoraStack* lora)
{
  // Config::flash: a low-rank projection is its pair and nothing else.
  if (l.lr != nullptr) {
    lowrank_gemm_(enc, x, x_off, *l.lr, y, y_off, M, N, K, lora);
    return;
  }
  const bool bias = !l.b.empty();
  // FP8: widened ONCE for the whole projection, ahead of every band,
  // into the dequant scratch -- `wl` is then an ordinary dense weight to
  // every route, i8 and LoRA fold below. The bias stays `l`'s.
  Linear fv;
  const Linear* wl = l.gc > 0 ? &l : fp8_dense_(enc, l, fv, N, K);
  if (wl == nullptr) { return; }
  // The int8 layout's operands: its own, or -- a w4 pack held as stored
  // -- the context's scratch, converted ONCE for all of the bands (and
  // for the dense stand-in below, which widens the same values).
  const SharedBuffer* fc = &wl->codes;
  const SharedBuffer* fcs = &wl->cscales;
  // A native W4A8 weight's int8 codes, decoded ONCE for all the bands.
  if (wl->gc > 0 && wl->cr_w4) {
    const std::size_t n = (std::size_t)N * (std::size_t)K;
    if (_cr_codes.empty() || _cr_codes.byte_size() < n) {
      _cr_codes = _mc->make_shared_buffer(n);
      if (_cr_codes.empty()) { _fp8_failed = true; return; }
    }
    const bool cb = !wl->f8_cb.empty();
    enc.set_function(_fn_w4a8_i8);
    enc.set_buffer(0, wl->codes);
    enc.set_buffer(1, _cr_codes);
    enc.set_constant(2, (std::uint32_t)n);
    enc.set_buffer(3, wl->f8_srel);
    enc.set_buffer(4, cb ? wl->f8_cb : wl->cscales);
    enc.set_constant(5, (std::uint32_t)wl->f8_qgroup);
    enc.set_constant(6, (std::uint32_t)(cb ? 1 : 0));
    enc.dispatch({(unsigned)n, 1, 1}, {256, 1, 1});
    fc = &_cr_codes;
  }
  if (wl->gc > 0 && wl->pc) {
    if (!_i8 || !_i8->encode_to_fast_scratch(enc, wl->codes, wl->scales,
                                             wl->qbias, wl->gc, N, K)) {
      return;
    }
    fc = &_i8->fast_scratch_codes();
    fcs = &_i8->fast_scratch_scales();
  }
  _flops.gemm(M, N, K);
  // The int8 layout's dense stand-in, widened only if a band needs it.
  Linear iv;
  const Linear* idense = nullptr;
  // Whether an adapter can run at all was settled in lora_stack_, so an
  // empty stack here simply means none is attached.
  const int nl = lora != nullptr ? lora->n : 0;
  // One route for the WHOLE projection, chosen at the full M so a band
  // never lands on a kernel the tuner did not measure, then the rows in
  // bands narrow enough for the mma tiles' 32-bit addressing. Below the
  // 2^31-byte line -- everything this model ran before 1344x768 -- the
  // band IS M and this is the single pass it always was. A banded
  // forward's band takes the whole sequence's route (_route_rows): the
  // tuner measured at the sequence, and a band looked up at its own rows
  // met the untuned fallback -- another kernel, and other bits.
  GemmRoute route = gemm_route_(_route_rows > 0 ? _route_rows : M, N, K);
  if (!route_ok_(route, M, N, K)) { route = gemm_route_(M, N, K); }
  const int band = mma_row_band(N, K);
  for (int m0 = 0; m0 < M; m0 += band) {
    const int rows = std::min(band, M - m0);
    const std::size_t xo = x_off + (std::size_t)m0 * K;
    const std::size_t yo = y_off + (std::size_t)m0 * N;
    // t = [scale *] x A^T for EVERY adapter, BEFORE the projection: the
    // fused tile reads one of them, and the unfused path does not care
    // which order the two halves are in. Each writes into its own slot
    // region, so these do not serialise on the scratch.
    std::size_t lo[kMaxLoraSlots]   = {};
    bool        scaled[kMaxLoraSlots] = {};
    for (int i = 0; i < nl; ++i) {
      const LoraStack::Use& u = lora->s[i];
      lo[i] = u.base + (std::size_t)m0 * u.f->rank;
      scaled[i] =
          lora_gemm_a_(enc, x, xo, *u.f, rows, K, u.scale, lo[i]);
    }
    // The base tile can absorb ONE adapter's second GEMM. It carries no
    // scale of its own, so only a slot whose strength already reached t
    // is eligible -- offering it another would run that adapter at 1.0.
    // The rest get their own dispatch, which is what a second adapter
    // costs and the only place it costs anything.
    int fold = -1;
    for (int i = 0; i < nl && fold < 0; ++i) {
      if (scaled[i]) { fold = i; }
    }
    bool folded = false;
    // THE INT8 LAYOUT (Linear::gc): I8GemmContext, its scratch, nothing
    // to fold. A band it declines -- the int8 route's row floor -- runs
    // dense from the layout widened into the dequant scratch.
    // ConvRot codes (cr): the activation rotated alike, then the same
    // token GEMM over the codes as stored.
    if (wl->gc > 0 && _i8 &&
        (wl->cr > 0
             ? _i8->fast_accepts(rows, N, K) &&
                   _i8->quantize_token_convrot(enc, x, xo, rows, K) &&
                   _i8->gemm_fast_quantized(enc, *fc, *fcs, wl->gc,
                                            SharedBuffer{}, y, yo, rows, N,
                                            K)
             : _i8->gemm_fast(enc, x, xo, *fc, *fcs, wl->gc, SharedBuffer{},
                              y, yo, rows, N, K))) {
      if (wl->cr > 0) { ++_cr_gemms; }
    } else {
      const Linear* dl = wl;
      if (wl->gc > 0) {
        if (idense == nullptr) {
          idense = i8_dense_(enc, *wl, *fc, *fcs, iv, N, K);
        }
        if (idense == nullptr) { return; }
        dl = idense;
      }
      gemm_route_dispatch_(enc, x, xo, *dl, y, yo, rows, N, K, route,
                           fold >= 0 ? lora->s[fold].f : nullptr,
                           &folded, fold >= 0 ? lo[fold] : 0);
    }
    for (int i = 0; i < nl; ++i) {
      if (folded && i == fold) { continue; }
      const LoraStack::Use& u = lora->s[i];
      lora_gemm_b_(enc, *u.f, y, yo, rows, N, scaled[i], u.scale, lo[i]);
    }
    if (bias) {
      enc.set_function(_fn_bias_add);
      enc.set_buffer(0, y, yo * 2);
      enc.set_buffer(1, l.b);
      enc.set_constant(2, N);
      enc.set_constant(3, rows * N);
      enc.dispatch({(unsigned)(rows * N), 1, 1}, {256, 1, 1});
    }
  }
}

// Pick the GEMM route per projection, by MEASURING it at the sequence
// length that is about to run.
//
// The crossover is a function of M, of each projection's (N, K), and of
// the machine -- see the table on gemm_route_. Three of the four are
// unknown until a graph asks for a geometry, and the fourth (the machine)
// is the one a constant in this file can never track: these kernels were
// tuned on a pre-matrix-core GPU, and an M5 will not agree.
//
// On M5 the candidates include the matrix-core tiles, so this one measure-
// ment answers BOTH "which steel tile" and "steel or matmul2d at all".
// Making that a threshold instead would repeat the mistake this tuner was
// written to fix, one generation later: the shipped BM128-at-M>=8192 rule
// was a constant copied from another model, and it was the SLOWEST arm at
// this model's own production geometry.
//
// The mma arms are timed WITH their dequant pass, which is what the
// forward pays: every block carries its own weights, so the dequant is per
// GEMM and not once per model. Timing it separately would flatter the
// matrix-core arm at exactly the short sequences where it is marginal.
//
// Runs ONCE per distinct sequence length, before the forward's command
// stream opens, over the four distinct projection shapes a block uses. It
// costs roughly three blocks' worth of GEMM -- ~10 s at the production
// geometry -- against a denoise loop of 20+ steps x 50 blocks, so under
// 1%. VPIPE_H3_NO_QMM_AUTOTUNE=1 skips it and keeps the fallback rule.

namespace {

// Does this route's RANKING move with the row count, or only its
// absolute time? Marked here, statically, per kernel -- it is a property
// of what the kernel does and not of the checkpoint or the machine.
//
// FALSE (steel). qmm walks the quantized weight inline, one output tile
// at a time, and every byte it touches it touches per tile. Double the
// rows and it does the same thing twice, so two steel routes keep their
// ratio all the way up.
//
// TRUE (mma). The matrix-core routes DEQUANTIZE the whole [N, K] weight
// into a dense bf16 buffer before they multiply -- 308 MB at the widest
// projection here -- and they pay that once per call whatever M is.
// Their time is therefore fixed + proportional, and at too few rows the
// fixed half dominates: MEASURED against the GEMM it is ~1% of a
// production-height call and ~11% of a 1k-row one. Timing them short
// charges them a cost the forward amortizes away, which is exactly how
// a tuner talks itself out of the faster kernel.
bool
route_m_sensitive_(H3Route r)
{
  return route_is_mma_(r);
}

// The rows a route has to be timed over. Both numbers are floors on the
// MEASUREMENT, never on what runs.
//
// 1024 for the flat routes is about filling the machine, and it is
// generous for that: the grid is two-dimensional and N alone already
// supplies 42 tiles at the narrowest projection here.
//
// 4096 for the fixed-cost ones is where the dequant has fallen to a few
// percent of the call -- close enough to its production share that it
// cannot reorder a field the run-to-run noise does not already reorder.
//
// That is also where it stops drifting, MEASURED on an M5 against the
// full-height answer at 16990 rows (67.5 s of tuning):
//
//   4096  qkv/o/fc1 = mma 128x256 tn2, fc2 = mma 128x256 + split7
//         -- the full-height answer exactly, in 16.5 s
//   2048  same tiles, split7 -> split4
//   1024  every shape drops to the plain 128x128 tile
//    512  ...and split-K disappears
//
// So the drift is real and it is one-directional: too few rows and the
// WIDE tiles and the deep split, which are the two things that need
// rows to pay for themselves, both lose to something narrower. A cap
// picked for cheapness rather than measured would have quietly tuned
// this model onto slower kernels and reported a tuned answer.
//
// VPIPE_H3_TUNE_ROWS overrides both, which is how the ladder above was
// taken and how to re-take it on a machine this was not tuned on.
int
route_tune_rows_(H3Route r, int ceiling)
{
  // The ceiling IS the override when there is one -- it is the rounded
  // form of the same number -- so a forced value reaches both floors
  // through here and the two can never disagree.
  if (tune_rows_override_() > 0) { return ceiling; }
  return route_m_sensitive_(r) ? kMmaTuneRows : kFlatTuneRows;
}


}  // namespace

// THE ATTENTION QUERY TILE, measured ON THE REAL WORKLOAD.
//
// The NAX attention holds a BQ-row query tile in registers and streams the
// whole K/V once per tile, so intensity is ~BQ flops per byte at any length.
// BQ = WM * 16 with TQ == 1, so BQ 128 is the same kernel with 8 simdgroups
// instead of 4: half the K/V re-read, half as many threadgroups in flight.
// Which way that trades is a property of the MACHINE and the SHAPE -- MEASURED
// bit-identical either way, an M5 Pro gains 1.13x at 19k rows and 1.22x at
// 100k, a 10-core M5 Air loses 5% at 9.4k and gains 8-13% at 19k-38k, and a
// 48q/12kv GQA shape gains nothing on either.
//
// So it is MEASURED HERE, on this model's own blocks, the way the ANE tier
// measures its split: the streamed path already commits and waits per block,
// so a block's wall time is there for the taking. Warm two blocks on the
// incumbent, alternate whole blocks three-and-three, keep the median winner.
// No synthetic dispatch, no truncated stand-in shape, and the samples are the
// real sequence at the real head count.
//
// The RESIDENT path has no per-block boundary -- the whole forward is one
// deferred stream -- so it cannot sample and keeps BQ 64.
void
MetalMiniMaxH3Transformer::tune_attn_tile_(int seq, bool dense)
{
  if (_attn_tile_latched || !_attn_nax) { return; }
  // Nothing to choose: too short for the wide tile to pay, or a forward whose
  // spans / Sol / Sage blocks are built for one tile size.
  if (!dense || seq < kAttnBqMinRows) { return; }
  if (const char* e = std::getenv("VPIPE_H3_ATTN_BQ")) {
    const int v = std::atoi(e);
    if (v == 64 || v == 128) {              // pinned (A/B)
      _attn_bq = v;
      _attn_tile_latched = true;
      return;
    }
  }
  if (std::getenv("VPIPE_H3_NO_ATTN_TILE_AUTOTUNE") != nullptr) {
    _attn_tile_latched = true;              // BQ 64 stands, unmeasured
    return;
  }
  // Untuned (Config::autotune): the wide tile, unmeasured -- here, past
  // kAttnBqMinRows on the NAX attention, it gained on both M5s measured
  // (1.13-1.22x on the Pro, 8-13% on the Air from 19k rows), and the
  // tiles are bit-identical, so the choice moves the time alone.
  if (!_cfg.autotune) {
    _attn_bq = 128;
    _attn_tile_latched = true;
    return;
  }
  // What an earlier load of this model measured at a length like this
  // one (tuned-answers.h): the probe's six blocks run half of them on the
  // losing tile, so a model reloaded for every clip lost that each time.
  // A HALF-OCTAVE band of the length, not the length: the tiles' ranking
  // moves slowly with it (BQ 128 gained 1.13x at 19k rows and 1.22x at
  // 100k on an M5 Pro), so clips of a similar size share one answer.
  int kept = 0;
  if (find_tuned(tuning_cache(_mc), attn_tile_key_(seq), kept) &&
      (kept == 64 || kept == 128)) {
    _attn_bq = kept;
    _attn_tile_latched = true;
    if (_mc->session() != nullptr) {
      _mc->session()->log_debug(fmt(
          "MetalMiniMaxH3Transformer: attention query tile -> BQ {} (the "
          "session's answer for {} rows)", _attn_bq, seq));
    }
    return;
  }
  _attn_tile_seq = seq;
}

TuneKey
MetalMiniMaxH3Transformer::attn_tile_key_(int seq) const
{
  const int band = seq > 0 ? (int)std::floor(2.0 * std::log2((double)seq))
                           : 0;
  return TuneKey("h3-attn-tile/1")("heads", _cfg.n_heads)
      ("head_dim", _cfg.head_dim)("stream", (int)_stream_blocks)
      ("seq_band", band);
}

// The tile the NEXT main block runs. Advances the probe only when a sample
// can actually come back (a streamed block, whose commit is waited for), so a
// plan and a note stay one to one.
int
MetalMiniMaxH3Transformer::plan_attn_tile_(bool wide_available, bool streaming)
{
  _attn_tile_probing = -1;
  if (!wide_available) { return 64; }
  if (_attn_tile_latched || !streaming) { return _attn_bq; }
  const int n = _attn_tile_blocks++;
  if (n < kTileWarmBlocks) { return 64; }   // clocks and caches settle first
  const int k = n - kTileWarmBlocks;
  if (k < kTileProbeBlocks) {
    const int tile = (k % 2 == 0) ? 64 : 128;
    _attn_tile_probing = (tile == 128) ? 1 : 0;
    return tile;
  }
  return _attn_bq;
}

// One block's wall time, charged to whichever tile it ran. Latches as soon as
// both rings are full: three samples each is what the alternation produces.
void
MetalMiniMaxH3Transformer::note_attn_tile_(double block_ms)
{
  const int a = _attn_tile_probing;
  _attn_tile_probing = -1;
  if (a < 0 || a > 1 || block_ms <= 0.0) { return; }
  note_autotune_sample();          // a timed sample, as a probe's is
  _attn_tile_ms[a][_attn_tile_n[a] % kTileRing] = block_ms;
  ++_attn_tile_n[a];
  if (_attn_tile_n[0] < kTileRing || _attn_tile_n[1] < kTileRing) { return; }
  auto median = [&](int i) {
    double t[kTileRing];
    for (int j = 0; j < kTileRing; ++j) { t[j] = _attn_tile_ms[i][j]; }
    for (int x = 0; x < kTileRing; ++x) {
      for (int y = x + 1; y < kTileRing; ++y) {
        if (t[y] < t[x]) { const double s = t[x]; t[x] = t[y]; t[y] = s; }
      }
    }
    return t[kTileRing / 2];
  };
  const double m64 = median(0), m128 = median(1);
  _attn_bq = (m128 > 0.0 && m128 < m64) ? 128 : 64;
  _attn_tile_latched = true;
  if (_attn_tile_seq > 0) {
    store_tuned(tuning_cache(_mc), attn_tile_key_(_attn_tile_seq), _attn_bq);
  }
  if (_mc != nullptr && _mc->session() != nullptr) {
    _mc->session()->log_normal(fmt(
        "MetalMiniMaxH3Transformer: attention query tile -> BQ {} (per-block "
        "median: BQ 64 {:.1f} ms, BQ 128 {:.1f} ms over {} probe blocks)",
        _attn_bq, m64, m128, kTileProbeBlocks));
  }
}

void
MetalMiniMaxH3Transformer::tune_qmm_(int M)
{
  if (_qmm_manual) { return; }   // the caller is driving; see set_qmm_tile
  // Keyed on what will be MEASURED, not on what the caller asked for --
  // see tune_ceiling_. Two video geometries above the ceiling share one
  // entry because they would produce one answer.
  const int key = tune_row_key(M);
  for (const QmmTuneSet& set : _qmm_tuned) {
    if (set.m == key) { return; }
  }
  // Nothing to choose: no wide steel twins built AND no matrix cores.
  if (_qmm_tile < 1 && !_use_mma2) { return; }
  // READ HERE, not once per process. A static latches whichever value
  // was set when the FIRST model in the process tuned -- so a test
  // binary that pins the tuner for one case and not another gets
  // whichever ran first, and the pinned case then autotunes anyway.
  // This runs once per (model, sequence length); a getenv is nothing
  // beside the sweep it guards.
  if (std::getenv("VPIPE_H3_NO_QMM_AUTOTUNE") != nullptr) { return; }
  // Untuned (Config::autotune): gemm_route_'s fallback rule, which is the
  // answer believed fastest without a timing -- matmul2d at every shape on
  // a GPU with matrix units (1.7-4.0x steel), the wide tile where K is
  // deep -- and the split-K plans' own rules (MmaSplitK::plan, the i8
  // context's unsplit default), none of them measured.
  if (!_cfg.autotune) { return; }

  // A resident block to borrow weights from. With streaming and no
  // pinned prefix the main stack is not in memory here, but the token
  // refiner always is and carries the same projection shapes.
  const Block* b = nullptr;
  if (!_blocks.empty() && !_blocks[0].qkv.empty()) { b = &_blocks[0]; }
  else if (!_refiner.empty() && !_refiner[0].qkv.empty()) {
    b = &_refiner[0];
  }
  if (b == nullptr) { return; }

  const Config& c = _cfg;
  const int H = c.hidden, I = c.inner(), F = c.ffn;
  struct Shape { const Linear* l; int N, K; const char* name; };
  const Shape shapes[] = {
      {&b->qkv, 3 * I,     H, "qkv"},
      {&b->out, H,         I, "o"},
      {&b->fc1, 2 * F,     H, "fc1"},
      {&b->fc2, H,         F, "fc2"},
  };
  // Input and output scratch, already sized for this sequence: s.qkv is
  // [M, 3I] (>= every K here) and s.ff is [M, 2F] (>= every N). Distinct
  // buffers, so no shape aliases its own source.
  const SharedBuffer& xin  = _s.qkv;
  const SharedBuffer& yout = _s.ff;
  if (xin.empty() || yout.empty() || _s.seq != M) { return; }
  // With a fused FF, `yout` is only as wide as 3*inner and fc1 has no
  // route to choose anyway -- it is the fused kernel at its own tile. So
  // it is skipped, and skipping it is REQUIRED, not an optimization:
  // tuning it would write 2*ffn columns into a row that is not that wide.
  const bool skip_fc1 = !_ff_needs_wide;

  static const GemmRoute kAll[] = {
      GemmRoute::kSteelBm32, GemmRoute::kSteelBm64, GemmRoute::kSteelBm128,
      GemmRoute::kMma128,    GemmRoute::kMma128x256,
      GemmRoute::kMma128x256Tn2,
  };

  // THE SESSION'S ANSWERS (tuned-answers.h). Every load of this model --
  // a host unloads it between clips -- measured all of the below again:
  // 2.8 s on an M5 Pro at 832x480, 12-16 s on the plain M5, before the
  // first block reported anything. A route is filed per shape under
  // everything that decides which arms run and what they cost: the
  // projection's shape and weight format, the rows timed, the tiles built
  // (steel twins, matmul2d, tn2), the mma floor, the i8 group the mma arms
  // go through (gemm_mma_ tries int8 first), and the pruning switch.
  KernelTuningCache* const answers = tuning_cache(_mc);
  static const bool kNoPrune =
      std::getenv("VPIPE_H3_TUNE_NO_PRUNE") != nullptr;
  const std::string sig =
      "qmm_tile=" + std::to_string(_qmm_tile) +
      " mma2=" + std::to_string((int)_use_mma2) +
      " tn2=" + std::to_string((int)_fn_dense_mma_tn2.valid()) +
      " mma_min_m=" + std::to_string(_mma_min_m) +
      " i8=" + std::to_string(_i8 ? _i8->group() : 0) +
      " prune=" + std::to_string((int)!kNoPrune);
  auto weight_format = [&](const Linear& l) {
    if (l.quantized) {
      return "w" + std::to_string(l.bits) + "g" +
             std::to_string(_quant_group);
    }
    if (l.is_fp8()) { return "f8_" + std::to_string((int)l.f8); }
    return std::string("dense");
  };

  std::vector<QmmTune> tuned;
  std::string detail;
  int tune_rows = 0;
  std::size_t n_pruned = 0;
  int n_measured = 0, n_kept = 0;
  const auto t0 = std::chrono::steady_clock::now();
  for (const Shape& sh : shapes) {
    if (skip_fc1 && sh.N == 2 * F) { continue; }
    // A projection in the int8 layout has no route to choose; nor has a
    // low-rank pair (Config::flash), which lowrank_gemm_ runs whatever
    // the route -- timing it would file the pair's answer as "dense".
    if (sh.l->gc > 0 || sh.l->lr != nullptr) { continue; }
    // Candidates are filtered per SHAPE, not once: route_ok_ takes
    // (M, N, K), and the tn2 tile in particular is legal for some of this
    // model's widths and not others.
    std::vector<GemmRoute> cands;
    for (GemmRoute r : kAll) {
      if (route_ok_(r, M, sh.N, sh.K)) { cands.push_back(r); }
    }
    if (cands.size() < 2) {
      if (!cands.empty()) { tuned.push_back(QmmTune{sh.N, sh.K, cands[0]}); }
      continue;
    }
    // How many rows this set has to be TIMED over. Not the caller's M:
    // at production geometry that is ~17k rows, and timing six routes
    // over four shapes there costs a minute of GPU before the first block
    // of the first step reports anything.
    //
    // Every route tiles the output and loops. Rows past the point where
    // the grid is full multiply every candidate's time by the same
    // factor, so the RANKING stops moving long before the row count does
    // -- and the grid is full from N alone here, since the narrowest tile
    // is 128 wide against a 5376-wide projection.
    //
    // What that argument does NOT cover is a route with an M-INDEPENDENT
    // cost, which is why the floor is a static property of the KERNEL
    // (route_m_sensitive_) rather than one number for the model.
    int tune_m = 0;
    bool any_mma = false;
    for (GemmRoute r : cands) {
      tune_m = std::max(tune_m, route_tune_rows_(r, _tune_ceiling));
      any_mma = any_mma || route_m_sensitive_(r);
    }
    // An mma route below _mma_min_m does not merely score badly -- it is
    // refused and silently dispatched as steel, which would time one
    // kernel in two arms. Never below the floor that decides that.
    if (any_mma) { tune_m = std::max(tune_m, _mma_min_m); }
    tune_m = ((tune_m + 127) / 128) * 128;    // whole tiles, no tail
    if (tune_m > M) { tune_m = M; }
    tune_rows = tune_m;

    // One arm, warm pass and timed round alike.
    //
    // No adapter: the tuner measures the BASE projection. The fold adds
    // ~1% of a tile's work and only to the two plain tiles, which is far
    // short of flipping a route, and giving the tuner an adapter would
    // make its choice depend on which LoRA happened to be loaded.
    //
    // Banded exactly as the forward encodes it. Unbanded, an mma route
    // past 2^31 bytes would silently skip its last tiles and be timed for
    // work it did not do, while steel -- which addresses in 64 bits --
    // did all of it. (At `tune_m` the band never fires; it is here
    // because what is timed has to be what runs.)
    auto time_route = [&](GemmRoute r) {
      return autotune_time(_mc, 1, [&](ComputeEncoder& enc) {
        dispatch_row_bands_(enc, xin, 0, *sh.l, yout, 0, tune_m, sh.N,
                            sh.K, r);
      });
    };

    // PRUNE ON A WARM PASS, which is how this gets cheaper without being
    // told anything about the machine it is on.
    //
    // The point of this tuner is that an M4 Pro, an M5, an M5 Max and
    // whatever comes next each end up on their own best kernel, so the
    // one thing it must not do is carry a constant fitted to the box it
    // was written on. But most of what it spends goes on arms that are
    // not close, and WHICH arms those are is itself something a
    // measurement can answer. So: run every candidate once, drop the ones
    // far behind the leader, and spend the timed rounds on what is left.
    // On this M5 that drops the three steel tiles because they measured
    // 3x behind; on a machine with no matrix cores nothing is dropped,
    // because the three steel tiles are within 1.2x of each other; on a
    // part where steel wins it is the matmul2d arms that go.
    //
    // THE THRESHOLD IS SET BY WHAT THE WARM PASS CAN ACTUALLY RESOLVE,
    // and that is much less than it looks. MEASURED on the M5, warm
    // against the timed mean, as a ratio to the leader:
    //
    //   fc1 route  warm .292 .316 .309 | .865 .932 1.000
    //              mean .289 .312 .306 | .866 .930 1.000
    //   fc2 route  warm .312 .339 .332 | .938 .976 1.000
    //              mean .314 .341 .335 | .992 .989 1.000
    //
    // Far-behind arms are identified exactly. Close ones are NOT: in the
    // split sweep on the same box, warm rated two arms .905 and .851
    // whose means were .990 and .996, and the first of them went on to
    // win the vote. A threshold at .85 would have pruned the winner.
    //
    // Hence 0.6: it removes only the hopeless, never reaches into the
    // cluster where the decision actually lives, and the two fastest
    // survive whatever the ratios say.
    //
    // VPIPE_H3_TUNE_NO_PRUNE=1 measures every candidate, which is how to
    // check that the pruned arms were not deciding anything. MEASURED
    // here: 16.7 s against 11.9, same routes.
    //
    // The session may already hold this shape's answer: then none of it
    // runs. The kept route must still be one of this shape's candidates
    // -- it always is under the same key; the check costs nothing and
    // keeps a bad entry from naming a kernel that cannot run here.
    const std::string wfmt = weight_format(*sh.l);
    const TuneKey rkey = TuneKey("h3-dit-route/1")("tiles", sig)
        ("fmt", wfmt)("rows", key)("tune_m", tune_m)
        ("N", sh.N)("K", sh.K);
    int kept = -1;
    bool have = find_tuned(answers, rkey, kept);
    if (have) {
      have = false;
      for (GemmRoute r : cands) { have = have || (int)r == kept; }
    }
    if (have) {
      ++n_kept;
    } else {
      ++n_measured;
    }
    if (!have && !kNoPrune && cands.size() > 2) {
      std::vector<double> warm(cands.size(), 0.0);
      bool timed = true;
      for (std::size_t i = 0; i < cands.size() && timed; ++i) {
        warm[i] = time_route(cands[i]);
        timed = warm[i] > 0.0;
      }
      if (timed) {
        std::vector<GemmRoute> keep;
        // Original order, so the vote's tie-break is stable.
        for (int i : tune_prune_survivors(warm, kPruneKeep)) {
          keep.push_back(cands[(std::size_t)i]);
        }
        n_pruned += cands.size() - keep.size();
        cands.swap(keep);
      }
    }

    GemmRoute win = (GemmRoute)kept;
    if (!have) {
      const int w = autotune_vote((int)cands.size(), /*rounds=*/2,
          /*reps_for_us=*/1,
          [&](int i) { return time_route(cands[(std::size_t)i]); });
      win = cands[(std::size_t)w];
      store_tuned(answers, rkey, (int)win);
    }
    tuned.push_back(QmmTune{sh.N, sh.K, win});
    if (!detail.empty()) { detail += " "; }
    detail += std::string(sh.name) + "=" + route_name_(win);
    // Second decision, only where a split is possible at all: with the tile
    // settled, is the contraction better split? Driven through the same
    // dispatcher, so the tuner compares the winning route against itself
    // with and without the split rather than against a stand-in. The route
    // has to be pinned first -- measuring both at once would confound them.
    // Keyed on the REAL M -- plan() matches the row count the forward
    // asks with -- but MEASURED at tune_m like everything else. Both
    // split paths already walk M in row blocks of their own choosing, so
    // above one block the decision no longer moves with M; tune_m is at
    // least one such block at every shape here.
    auto run_route = [&](ComputeEncoder& enc) {
      dispatch_row_bands_(enc, xin, 0, *sh.l, yout, 0, tune_m, sh.N, sh.K,
                          win);
    };
    // What `run_route` encodes, for the split tuners' session keys: they
    // see a closure, not the route, the format or the rows it times.
    const std::string caller = "h3-dit/1 " + sig + " fmt=" + wfmt +
        " route=" + route_name_(win) + " tune_m=" + std::to_string(tune_m);
    // WHICH SPLIT TO TUNE FOLLOWS FROM WHICH ARM WILL RUN. gemm_ tries
    // the int8 GEMM before MmaSplitK, so on a shape int8 accepts the
    // dense split never runs -- and tuning it there would compare
    // identical work and record a winner that means nothing. The two are
    // mutually exclusive for exactly that reason, not merely by taste.
    if (_i8 && _i8->accepts(tune_m, sh.N, sh.K) &&
        _i8->split_available()) {
      const int sp = _i8->tune(_mc, sh.K, sh.N, M, run_route, caller);
      if (sp > 0) { detail += "+i8split" + std::to_string(sp); }
    } else if (route_is_mma_(win)) {
      const int sp = _splitk.tune(_mc, sh.K, sh.N, M, run_route, caller);
      if (sp > 0) { detail += "+split" + std::to_string(sp); }
    }
  }
  const double ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - t0).count();
  // A set the session answered whole was not measured: the count is of
  // measurements (qmm_tune_count's contract), and a test reads it so. A
  // set whose every shape had one candidate counts, as it always did.
  if (n_measured > 0 || n_kept == 0) { ++_qmm_tune_count; }
  // Bounded: a pathological caller sweeping sequence lengths must not
  // grow this without limit, and the oldest entry is the one least
  // likely to come back.
  if (_qmm_tuned.size() >= 8) { _qmm_tuned.erase(_qmm_tuned.begin()); }
  _qmm_tuned.push_back(QmmTuneSet{key, std::move(tuned)});
  // The row count MEASURED, which is also the cache key. The caller's own
  // row count is in the debug line below and in the first-forward log; it
  // is deliberately not what this string names, because after the
  // bucketing it is not what the answer belongs to.
  _qmm_tuning_desc = std::to_string(key) + " rows: " + detail;
  if (_mc->session() != nullptr) {
    _mc->session()->log_debug(fmt(
        "[h3-dit] qmm autotune for {} rows, timed over {}: {} "
        "({:.0f} ms, {} arm(s) pruned on the warm pass; {} shape(s) "
        "measured, {} from the session's answers)",
        M, tune_rows, detail, ms, n_pruned, n_measured, n_kept));
  }
}

// ---- rope ------------------------------------------------------------

void
MetalMiniMaxH3Transformer::build_rope_(const h3::PackedLayout& L,
                                       SharedBuffer& cos_out,
                                       SharedBuffer& sin_out) const
{
  // Per row: the three axis coordinates each multiply the SAME inv_freq
  // table, and the three blocks are concatenated to 3 * rope_freq_dim.
  // The reference then concatenates that with itself to reach the 96
  // rotated channels -- the second copy is identical, so only the first
  // half is stored and the kernel indexes both halves into it.
  //
  // PRECISION IS THE REFERENCE'S, NOT THE BEST AVAILABLE. Both ComfyUI
  // and diffusers cast the position to fp32 before multiplying, and then
  // round the rotation table to the block stack's dtype -- bf16 -- before
  // it is applied (`table.to(dtype)` / `cos.to(hidden_states.dtype)`).
  // This evaluated the angle in double and kept an fp32 table, which is
  // MORE exact than anything the checkpoint has ever been fed.
  //
  // MEASURED on a real 36556-row request: the bf16 cast moves the table
  // by 6.0e-4 mean / 2.0e-3 max per element, which is 320x the 1.9e-6
  // the double-vs-fp32 angle was worth. Being more exact is not neutral
  // when the quantization may be baked into what the model learned, so
  // the default reproduces it; `VPIPE_H3_ROPE_FP32=1` restores the old
  // table for an A/B.
  const int F = _cfg.rope_freq_dim;
  const int half = 3 * F;
  auto* cb = static_cast<float*>(cos_out.contents());
  auto* sb = static_cast<float*>(sin_out.contents());
  const char* fp32_env = std::getenv("VPIPE_H3_ROPE_FP32");
  const bool  keep_fp32 = fp32_env != nullptr && fp32_env[0] == '1';
  // Once per process: a run has to say which table it used, because the
  // two are indistinguishable in the output and the difference is the
  // kind that only shows up in a careful measurement weeks later.
  static bool said = false;
  if (!said && _mc != nullptr && _mc->session() != nullptr) {
    said = true;
    _mc->session()->log_normal(fmt(
        "MetalMiniMaxH3Transformer: rope table {}",
        keep_fp32 ? "fp32 (angles in double) -- MORE exact than the reference"
                  : "bf16, angles fp32 -- matching ComfyUI / diffusers"));
  }
  // Round-to-nearest-EVEN on the top 16 bits, which is what torch's
  // `.to(torch.bfloat16)` does. The buffer stays fp32; only the VALUE is
  // quantized, so the kernels are untouched.
  auto bf16_rne = [](float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, sizeof u);
    const std::uint32_t lsb  = (u >> 16) & 1u;
    const std::uint32_t bias = 0x7fffu + lsb;
    u += bias;
    u &= 0xffff0000u;
    float o;
    std::memcpy(&o, &u, sizeof o);
    return o;
  };
  for (int s = 0; s < L.seq_len; ++s) {
    const double* p = &L.position_ids[(std::size_t)s * 3];
    for (int a = 0; a < 3; ++a) {
      for (int i = 0; i < F; ++i) {
        const std::size_t o = (std::size_t)s * half + (std::size_t)(a * F + i);
        if (keep_fp32) {
          // The old path. Evaluated in double: the positions are absolute
          // and scaled by 32 over tens of thousands of rows, so the
          // angles are large.
          const double ang = p[a] * (double)_inv_freq[(std::size_t)i];
          cb[o] = (float)std::cos(ang);
          sb[o] = (float)std::sin(ang);
        } else {
          const float ang = (float)p[a] * _inv_freq[(std::size_t)i];
          cb[o] = bf16_rne(std::cos(ang));
          sb[o] = bf16_rne(std::sin(ang));
        }
      }
    }
  }
}

// ---- the timestep MLP, on the host in f32 ----------------------------

void
MetalMiniMaxH3Transformer::time_mlp_row_(double t, bool endpoint,
                                         float* out, bool base_only) const
{
  const int F = _cfg.freq_dim, H = _cfg.time_hidden, D = mlp_dim_();
  std::vector<float> row((std::size_t)F), h1((std::size_t)H);
  const int half = F / 2;
  // Diagnostic: the scale the sinusoidal grid sees. At t in [0, 1] every
  // angle is tiny and the embedding is nearly CONSTANT across the
  // schedule, which reads as a model that cannot tell its own noise
  // level. 1000 is the flow-scheduler convention.
  double tscale = 1.0;
  if (const char* ts = std::getenv("VPIPE_H3_TSCALE")) {
    tscale = std::atof(ts);
  }
  // diffusers Timesteps(freq_dim, flip_sin_to_cos=True,
  // downscale_freq_shift=0): cos first, then sin. Timesteps arrive in
  // [0, 1] UNSCALED -- there is no 1000x here, which is the scale every
  // other flow model in this tree conditions on. An ENDPOINT goes
  // through the same projection: upstream copies `time_proj` for it.
  for (int i = 0; i < half; ++i) {
    const double fr = std::exp(-std::log(1e4) * (double)i / (double)half);
    const double ang = t * tscale * fr;
    row[(std::size_t)i] = (float)std::cos(ang);
    row[(std::size_t)(half + i)] = (float)std::sin(ang);
  }
  // Flash's endpoint embedder has weights of its own (Config::flash); a
  // flow-map ADAPTER's endpoint is the base embedder plus its factors.
  const bool own = endpoint && _flow_builtin && !base_only;
  const std::vector<float>& in_w = own ? _end_in_w : _time_in_w;
  const std::vector<float>& in_b = own ? _end_in_b : _time_in_b;
  const std::vector<float>& out_w = own ? _end_out_w : _time_out_w;
  const std::vector<float>& out_b = own ? _end_out_b : _time_out_b;
  for (int o = 0; o < H; ++o) {
    float acc = in_b[(std::size_t)o];
    const float* w = &in_w[(std::size_t)o * F];
    for (int i = 0; i < F; ++i) { acc += w[i] * row[(std::size_t)i]; }
    h1[(std::size_t)o] = acc;
  }
  // Each live slot's adapter on proj_in, PRE-activation. The endpoint
  // embedder is the flow-map slot's own copy and takes only its own
  // factors (see bind_flow_map_).
  for (std::size_t si = 0; !base_only && si < _lora.size(); ++si) {
    const LoraSlot& sl = _lora[si];
    if (endpoint) {
      if ((int)si == _flow.slot) {
        sl.end_in.apply(row.data(), sl.scale, h1.data());
      }
    } else {
      sl.time_in.apply(row.data(), sl.scale, h1.data());
    }
  }
  for (int o = 0; o < H; ++o) {
    const float a = h1[(std::size_t)o];
    h1[(std::size_t)o] = a / (1.0f + std::exp(-a));   // silu
  }
  for (int o = 0; o < D; ++o) {
    float acc = out_b[(std::size_t)o];
    const float* w = &out_w[(std::size_t)o * H];
    for (int i = 0; i < H; ++i) { acc += w[i] * h1[(std::size_t)i]; }
    out[o] = acc;
  }
  for (std::size_t si = 0; !base_only && si < _lora.size(); ++si) {
    const LoraSlot& sl = _lora[si];
    if (endpoint) {
      if ((int)si == _flow.slot) {
        sl.end_out.apply(h1.data(), sl.scale, out);
      }
    } else {
      sl.time_out.apply(h1.data(), sl.scale, out);
    }
  }
}

bool
MetalMiniMaxH3Transformer::time_embedding(const std::vector<float>& timesteps,
                                          const std::vector<float>* endpoints,
                                          std::vector<float>* out) const
{
  const int n_t = (int)timesteps.size();
  const int D = mlp_dim_();
  if (out == nullptr || n_t <= 0) { return false; }
  // PRUNED: the point of the curve each timestep lands on, t clamped to
  // [0, 1] as ComfyUI clamps it (a no-op for every timestep H3 makes) --
  // unless an adapter moves the embedding (pruned_projects_), which is
  // then the released one, projected below.
  const bool project = pruned_projects_() || _pruned_at_load;
  if (_cfg.pruned() && !project) {
    std::vector<float> t(timesteps);
    for (float& v : t) { v = std::min(1.0f, std::max(0.0f, v)); }
    out->assign((std::size_t)n_t * _cfg.time_dim, 0.0f);
    curve_coords(_adaln_t_table, _cfg.curve_grid, t, out->data(),
                 _cfg.time_dim);
    return true;
  }
  if (!mlp_embedding_(timesteps, endpoints, out)) { return false; }
  if (project) {
    // The released embedding, silu'd and rounded to bf16 as the released
    // AdaLN reads it (time_embed_), onto the curve's coordinates:
    // c = pinv (s - m). What it leaves off the curve is the bake's
    // (bake_adaln, pruned) -- of the same rounded s, so the two parts
    // add up to the released W s + b.
    const int R = _cfg.time_dim;
    std::vector<float> pts((std::size_t)n_t * R);
    for (int t = 0; t < n_t; ++t) {
      const float* e = out->data() + (std::size_t)t * D;
      for (int k = 0; k < R; ++k) {
        const float* pk = _basis.pinv.data() + (std::size_t)k * D;
        double acc = 0.0;
        for (int j = 0; j < D; ++j) {
          acc += (double)pk[j] *
                 ((double)silu_bf16_(e[j]) - (double)_basis.m[(std::size_t)j]);
        }
        pts[(std::size_t)t * R + k] = (float)acc;
      }
    }
    *out = std::move(pts);
  }
  return true;
}

bool
MetalMiniMaxH3Transformer::mlp_embedding_(
    const std::vector<float>& timesteps, const std::vector<float>* endpoints,
    std::vector<float>* out) const
{
  const int n_t = (int)timesteps.size();
  const int F = _cfg.freq_dim, H = _cfg.time_hidden, D = mlp_dim_();
  if (out == nullptr || n_t <= 0 || (int)_time_in_w.size() != H * F ||
      (int)_time_out_w.size() != D * H) {
    return false;
  }
  // The flow-map blend, or the plain embedder. Off at strength 0 in
  // BOTH halves -- see two_time_active() -- so an endpoint handed to a
  // model with no live flow-map adapter is ignored rather than refused:
  // the caller may not know the strength was turned down.
  const bool two = two_time_active();
  if (two && (endpoints == nullptr || (int)endpoints->size() != n_t)) {
    return false;
  }
  out->assign((std::size_t)n_t * (std::size_t)D, 0.0f);
  std::vector<float> er(two ? (std::size_t)D : 0);
  for (int t = 0; t < n_t; ++t) {
    float* dst = out->data() + (std::size_t)t * D;
    time_mlp_row_((double)timesteps[(std::size_t)t], false, dst);
    if (!two) { continue; }
    time_mlp_row_((double)(*endpoints)[(std::size_t)t], true, er.data());
    // emb_t + gate * (emb_r - emb_t), term for term as upstream writes
    // it: rearranged to (1-g) emb_t + g emb_r it rounds differently in
    // f32, and this module is the one place that rounding is coherent
    // across every block and every step.
    const float g = _flow.gate;
    for (int o = 0; o < D; ++o) {
      dst[o] = dst[o] + g * (er[(std::size_t)o] - dst[o]);
    }
  }
  return true;
}

bool
MetalMiniMaxH3Transformer::time_embed_(const std::vector<float>& timesteps,
                                       const std::vector<float>* endpoints,
                                       SharedBuffer& out) const
{
  const int n_t = (int)timesteps.size();
  const int D = _cfg.time_dim;
  if (n_t <= 0 || out.byte_size() < (std::size_t)n_t * D * 2) { return false; }
  std::vector<float> temb;
  if (!time_embedding(timesteps, endpoints, &temb)) { return false; }
  auto* dst = static_cast<std::uint16_t*>(out.contents());
  for (std::size_t i = 0; i < temb.size(); ++i) {
    // Every AdaLN module applies its OWN silu to temb and casts the
    // result to its projection's dtype, so the activation runs at f32
    // here and only its output rounds to bf16. That order is the
    // reference's and its comment says why: rounding BEFORE the
    // activation biases every block's modulation identically at every
    // step, which then accumulates coherently down the denoising
    // trajectory instead of averaging out.
    const float acc = temb[i];
    // Pruned, the projections read the point as it is (no silu); this
    // copy is what an adapter's AdaLN modules read (pruned_mod_ reads
    // the f32 point).
    dst[i] = f32_to_bf16_(_cfg.pruned() ? acc
                                        : acc / (1.0f + std::exp(-acc)));
  }
  return true;
}

std::size_t
MetalMiniMaxH3Transformer::adaln_table_bytes() const
{
  std::size_t n = _final_adaln_tab.byte_size();
  for (const SharedBuffer& b : _adaln_tab) { n += b.byte_size(); }
  return n;
}

// The AdaLN bake is the one reader in this model whose tensors are all
// the SAME SHAPE -- 50 projections of [96768, time_dim], byte for byte
// identical in size. That is what makes the fast read available to it:
// refill_streamed_tensor needs a destination the caller already owns,
// and the route this replaces allocated a fresh set per block and threw
// it away, so there was never a buffer to refill.
//
// It matters because the bake is the single largest read in a run. At
// the released 8-bit config the projections are 13.86 GB, 39.3% of the
// checkpoint, and MEASURED on an M5 over the real tensors (arms
// interleaved, order rotated, no block read by both) the mapped memcpy
// this used runs at 1.32-1.36 GB/s against 5.97-5.98 GB/s for a pread
// into a buffer that exists. That is ~10 s against ~2 s, before the
// first step reports anything.
//
// Block 0 still goes through linear_(): that is where `quantized` and
// `bits` are derived from the shapes, and one block on the old path
// against forty-nine is not worth a second copy of that reasoning. It
// also makes the fallback trivial -- anything the refill will not serve
// rebuilds here and becomes the destination for the blocks after it, so
// a checkpoint with a shape or dtype this route cannot place is slower
// and not wrong.
bool
MetalMiniMaxH3Transformer::adaln_into_(const std::string& nm, Linear& dst)
{
  if (!dst.empty() &&
      (dst.is_fp8() || !minimax_h3::assembled_parts(_ws->src(), nm).empty())) {
    if (linear_matches_(*_ws, nm, dst) && refill_linear_(*_ws, nm, dst)) {
      return true;
    }
  } else if (!dst.empty()) {
    // bf16, because that is what this model reads a projection as: the
    // f16 scales and biases are converted by to_bf16_() on the old path
    // and in place here, to the same bits.
    const SharedBuffer* parts[] = {
        dst.quantized ? &dst.codes : &dst.w,
        &dst.scales, &dst.qbias, &dst.b,
    };
    const char* suffix[] = {".weight", ".scales", ".biases", ".bias"};
    bool all = true;
    for (int i = 0; i < 4 && all; ++i) {
      // A Linear that never had this part (an unquantized projection has
      // no scales) is not a refusal -- there is nothing to refill.
      if (parts[i]->empty()) { continue; }
      all = refill_streamed_tensor(*_ws, nm + suffix[i], *parts[i],
                                   RefillDst::kBf16) == Refill::kFilled;
    }
    if (all) { return true; }
  }
  dst = linear_(*_ws, nm, true, Retain::Streamed);
  return !dst.empty();
}

bool
MetalMiniMaxH3Transformer::bake_adaln(
    const std::vector<std::vector<float>>& schedule, std::string* err,
    const std::vector<std::vector<float>>* endpoints)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = "minimax-h3 bake_adaln: " + m; }
    return false;
  };
  if (schedule.empty()) { return fail("empty schedule"); }
  if (_mc == nullptr || _ws == nullptr) { return fail("no weights"); }
  if (_bake_held) {
    return fail("held unbaked: a LoRA trainer owns this model, and its "
                "steps read the projections a bake would retire");
  }
  const Config& c = _cfg;
  // Pruned, a projection is [D, 8] -- 1.5 MB, read once at load and held
  // -- so a table of its rows would hold more than it retires. What IS
  // baked there is the part an adapted embedding leaves off the curve
  // (below), which only an adapter on the timestep MLP makes.
  if (c.pruned() && !pruned_projects_()) {
    return fail("the pruned AdaLN reads its curve's few columns and is held "
                "from load; nothing to bake");
  }
  const int D = c.adaln_out();
  const int FD = 2 * c.hidden;

  // A step's timesteps land CONTIGUOUSLY, so a block binds its slice at
  // an offset rather than gathering rows. The condition timestep repeats
  // in every step's group; deduplicating it would save one row in three
  // and cost a gather, which is the wrong trade at these sizes.
  // Under a live flow-map adapter the table is a function of (t, r), so
  // the endpoints are concatenated in the same order and a schedule
  // without them is refused -- a table built from t alone would be the
  // base model's modulation under the adapter's blocks.
  const bool two = two_time_active();
  if (two && (endpoints == nullptr || endpoints->size() != schedule.size())) {
    return fail("a flow-map adapter is live and the schedule carries no "
                "endpoints");
  }
  std::vector<float> all, all_r;
  _adaln_row0.clear();
  _adaln_nt.clear();
  for (std::size_t si = 0; si < schedule.size(); ++si) {
    const std::vector<float>& st = schedule[si];
    if (st.empty()) { return fail("a step with no timesteps"); }
    _adaln_row0.push_back((int)all.size());
    _adaln_nt.push_back((int)st.size());
    all.insert(all.end(), st.begin(), st.end());
    if (two) {
      const std::vector<float>& er = (*endpoints)[si];
      if (er.size() != st.size()) {
        return fail(fmt("step {} has {} timesteps and {} endpoints", si,
                        st.size(), er.size())());
      }
      all_r.insert(all_r.end(), er.begin(), er.end());
    }
  }
  const int T = (int)all.size();

  // BAKED ALREADY for this schedule -- a model kept warm into the next
  // clip (a stage's keep_loaded), the same steps and shift: the same
  // timesteps, endpoints and adapter strengths (an adapter on the
  // timestep MLP moves the embedding) make the same tables, so they are
  // kept. A split rank reads its 25 GB of AdaLN projections for them
  // otherwise, every clip.
  std::vector<float> scales;
  for (const LoraSlot& sl : _lora) { scales.push_back(sl.scale); }
  if (!c.pruned() && !_adaln_tab.empty() && !_final_adaln_tab.empty() &&
      all == _baked_t && all_r == _baked_r && scales == _baked_scales &&
      std::getenv("VPIPE_H3_REBAKE") == nullptr) {
    if (_mc->session() != nullptr) {
      _mc->session()->log_debug(fmt(
          "MetalMiniMaxH3Transformer: AdaLN tables for these {} steps "
          "kept from the last bake", schedule.size()));
    }
    return true;
  }
  _baked_t.clear();

  // The size grows with the step count, and past some point holding the
  // table is worse than recomputing it -- so this REFUSES rather than
  // silently taking a bad trade. The default budget is generous next to
  // what it replaces (12.9 GB of weights at the released config) and
  // still bounds a long schedule: 32 steps is ~930 MB.
  const std::size_t kBudget = adaln_table_budget_();
  const std::size_t want =
      (std::size_t)T * (std::size_t)D * 2 * (std::size_t)c.n_layers +
      (std::size_t)T * (std::size_t)FD * 2;
  if (want > kBudget) {
    return fail(fmt("{} steps would need {} MB of tables, over the {} MB "
                    "budget (VPIPE_H3_ADALN_BAKE_MAX_MB)",
                    schedule.size(), want >> 20, kBudget >> 20)());
  }

  if (c.pruned()) {
    return bake_pruned_off_curve_(all, two ? &all_r : nullptr, err);
  }

  // The timestep MLP for EVERY row at once, on the host in f32 exactly
  // as a single step would do it.
  SharedBuffer temb =
      _mc->make_shared_buffer((std::size_t)T * (std::size_t)c.time_dim * 2);
  if (temb.empty()) { return fail("temb allocation failed"); }
  if (!time_embed_(all, two ? &all_r : nullptr, temb)) {
    return fail("time embedding failed");
  }

  // CAVEAT ON THIS NUMBER, which is a byte count and not a measurement.
  //
  // Releasing a weight that was MAPPED drops a view into the shard and
  // frees no physical memory -- the mapping is whole-shard and stays --
  // so in the preloading arm (see kept_residency_) this over-reports.
  // It is left as a byte count anyway because there is no cheap
  // predicate for "was this backed by a file": SharedBuffer::is_owned()
  // answers a DIFFERENT question (did this handle allocate the bytes, or
  // is it an alias of a cached tensor), and filtering on it reports 0 MB
  // in every arm -- including the streamed one, where the bytes really
  // are released. Measured that mistake before believing it.
  //
  // The bake's other win -- not running 51 projections per step -- is
  // real in both arms and is not what this number is about.
  auto lin_bytes = [](const Linear& l) {
    return l.w.byte_size() + l.b.byte_size() + l.codes.byte_size() +
           l.scales.byte_size() + l.qbias.byte_size() +
           l.f8_scale.byte_size() + l.f8_srel.byte_size() +
           l.f8_cb.byte_size();
  };
  std::size_t freed = 0;
  _adaln_tab.clear();
  _adaln_tab.resize((std::size_t)c.n_layers);
  // ONE set of destinations for all 50, refilled in place -- see
  // adaln_into_. Released at the end of the bake; holding 276 MB for the
  // rest of a run on the box this streams for would give back a good
  // part of what the bake just freed.
  Linear held;
  for (int i = 0; i < c.n_layers; ++i) {
    // Take the projection from wherever it is. A resident block already
    // holds it; a streamed one does not, and reading JUST this tensor is
    // the point -- the bake never needs the rest of the block, so it
    // touches the 13.9 GB once and nothing else.
    const Linear* ada = nullptr;
    if ((std::size_t)i < _blocks.size() && !_blocks[(std::size_t)i].adaln.empty()) {
      ada = &_blocks[(std::size_t)i].adaln;
    } else {
      if (!adaln_into_(blk_("blocks.", i, "") + "adaln_proj.linear", held)) {
        return fail(fmt("block {} has no adaln", i)());
      }
      ada = &held;
    }
    SharedBuffer tab =
        _mc->make_shared_buffer((std::size_t)T * (std::size_t)D * 2);
    if (tab.empty()) { return fail(fmt("table {} allocation failed", i)()); }
    {
      CommandStream st = _mc->make_command_stream();
      {
        ComputeEncoder enc = st.begin_compute();
        gemm_(enc, temb, 0, *ada, tab, 0, T, D, c.time_dim);
      }
      _flops.flush(st);
      // CHECKED, because a discarded status here is the worst kind of
      // silence this model can produce. The table is a FRESH allocation:
      // if the GEMM's command buffer fails -- out of memory is the way,
      // and the video geometries put ~10 GB of scratch beside the
      // weights -- nothing has written it, and every block then
      // modulates every row of every step with whatever those pages
      // held. That is a whole-latent corruption in BOTH modalities from
      // a run that reported success.
      std::string bake_err;
      if (_fp8_failed) {
        _fp8_failed = false;
        return fail(fmt("AdaLN bake of block {}: its FP8 projection could "
                        "not be widened", i)());
      }
      if (!st.commit().wait_ok(&bake_err)) {
        return fail(fmt("AdaLN bake of block {} failed: {}", i,
                        bake_err.empty() ? std::string("GPU error")
                                         : bake_err)());
      }
    }
    _adaln_tab[(std::size_t)i] = std::move(tab);
    // Release the weights. For a resident model this IS the win; for a
    // streamed one the win is that load_block_ stops asking for them.
    freed += lin_bytes(*ada);
    if ((std::size_t)i < _blocks.size()) {
      _blocks[(std::size_t)i].adaln = Linear{};
    }
  }

  // Same two cases as the blocks, and the final layer needs them for the
  // same reason the blocks do: a SECOND bake (a new schedule on a model
  // that already baked one) finds this released and has to re-read it.
  // Missing that made re-baking silently project against an empty
  // weight, which minimax_h3_dit.denoise_holds_the_anchors caught as two
  // denoise runs disagreeing -- not as a failure at the bake.
  // The blocks are done with it. The final layer is a different shape
  // and reads its own.
  held = Linear{};

  Linear fheld;
  const Linear* fada = &_final_adaln;
  if (_final_adaln.empty()) {
    fheld = linear_(*_ws, "final_layer.adaln_proj.linear", true,
                    Retain::Streamed);
    if (fheld.empty()) { return fail("final_layer has no adaln"); }
    fada = &fheld;
  }
  _final_adaln_tab =
      _mc->make_shared_buffer((std::size_t)T * (std::size_t)FD * 2);
  if (_final_adaln_tab.empty()) { return fail("final table alloc failed"); }
  {
    CommandStream st = _mc->make_command_stream();
    {
      ComputeEncoder enc = st.begin_compute();
      gemm_(enc, temb, 0, *fada, _final_adaln_tab, 0, T, FD, c.time_dim);
    }
    _flops.flush(st);
    // Same reasoning as the per-block tables above: unwritten here is
    // silent, and it reaches the output layer of every step.
    std::string bake_err;
    if (!st.commit().wait_ok(&bake_err)) {
      return fail(fmt("AdaLN bake of the final layer failed: {}",
                      bake_err.empty() ? std::string("GPU error")
                                       : bake_err)());
    }
  }
  freed += lin_bytes(*fada);
  _final_adaln = Linear{};

  // 13.2 GB of per-step projections just stopped existing, and that is
  // not something the residency policy can see or predict. Anything it
  // concluded about this box a moment ago was measured against a load
  // this model no longer carries, so the ratchet starts over.
  _resid.note_landscape_changed();

  // NOT RECYCLABLE from here on.
  //
  // The bake reads every adaln_proj uncached and replaces it with a
  // table built for THIS schedule, then releases the projections. The
  // checkpoint on disk is untouched -- and if the pool held only the
  // checkpoint this would not matter. What it holds is the set a model
  // was built from, and a relaunch that recycled it would find a model
  // whose tables are right for a step count it does not share, and whose
  // projections are gone.
  //
  // Said here rather than at the pool, because here is the only place
  // that knows the specialisation happened.
  if (_ws) {
    _ws->set_not_recyclable(fmt(
        "AdaLN baked for a {}-step schedule", schedule.size())());
  }

  // A new run: a pool ceiling some earlier model collapsed may be asked
  // about again. See WiredPool::retry.
  _wire.new_run();

  // Both of BlockResidency's rates are tuned for a 30-step schedule and
  // are wrong for a 5-step turbo one, in the same direction.
  //
  // The per-forward cap exists so the residency MEASUREMENT gets a look
  // before the whole checkpoint has been admitted -- so what it should
  // bound is "blocks per look", and the number of looks is the number of
  // steps. A constant 8 lets a 30-step run reach 50 blocks with 20 looks
  // to spare and caps a 5-step run at 40 it can never use. Sized so the
  // set converges by the penultimate step, every schedule gets the same
  // number of chances to react rather than the same number of blocks.
  //
  // Recovery has the same defect: one block per three quiet forwards
  // cannot undo a shed inside a 5-step run at all, which is how a single
  // sample taken during the bake decided the whole of it.
  //
  // ALL OF THIS IS STREAMING-ONLY. Under preload every block is already
  // resident, so `streaming` is false for every block of every forward
  // and admit() is never reached -- the cap would gate nothing. It was
  // computed and PRINTED anyway, which put "residency probe 26 blocks of
  // 50" under a run that had just announced PRELOAD and read as a
  // streaming model that had pinned half its stack.
  if (_stream_blocks) {
    const int steps = (int)schedule.size();
    // The PROBE is a question about ROOM, not about the schedule.
    //
    // On a box with space free, the right first forward is a large one:
    // a block admitted on forward 1 is reused by every forward after it,
    // one admitted on the last is reused by nothing. So this asks how
    // many blocks fit RIGHT NOW and commits half of them, then
    // BlockResidency doubles per healthy forward -- which reaches the
    // whole stack in two or three forwards on a roomy box and stays
    // small on a tight one, without either answer being written down in
    // advance.
    //
    // THREE QUARTERS rather than all of it, because the measurement
    // that would say this was too much does not exist until the next
    // forward. That is the safe margin -- and it is a margin on top of
    // two others, which is why it can be this generous: the figure is
    // already 90% of RECLAIMABLE physical memory, and already clamped
    // to what can be wired. Spreading over the schedule was not a
    // margin at all, it was just slower everywhere.
    //
    // A ONE-step schedule is the exception: it has no second forward, so
    // nothing kept is ever reused and every admission is a block-sized
    // memcpy plus an mlock paid for nothing.
    int probe = 1;
    if (steps > 1 && _wire.on()) {
      // WIRING ON: NO RATE LIMIT. Take everything the box will give on
      // the first pass.
      //
      // The cap exists because admit()'s gate is arithmetic over
      // `available_physical`, which counts file cache -- on a streaming
      // model mostly the checkpoint that model just read, so the signal
      // says "room" the more it streams. The true signal was the
      // mincore walk, which arrives once per forward, so the cap bounded
      // what could be committed before the first evidence.
      //
      // Wiring replaces that evidence with a SYNCHRONOUS one. mlock
      // either takes the block or refuses it, per block, before it is
      // kept -- and a refusal collapses the pool to what was
      // granted, so admissions stop on the spot. There is no window
      // between committing and finding out, which is the only thing the
      // cap was buying. (And since the walk now skips wired buffers,
      // waiting for it would be waiting for a measurement that reports
      // nothing.)
      //
      // What it COSTS is a whole extra pass of reads. A block not
      // admitted on forward 1 was still read from disk, used and
      // dropped -- so capping at 26 of 50 means 24 blocks re-read on
      // forward 2 for nothing, ~9.4 GB at this model's sizes.
      probe = c.n_layers;
    } else if (steps > 1) {
      const std::size_t blk = resident_block_bytes_();
      const auto mb = _mc->memory_budget();
      std::size_t room = (std::size_t)((double)mb.available_physical * 0.9);
      const std::size_t keep = _resid.reserve();
      room = room > keep ? room - keep : 0;
      if (blk > 0) {
        const std::size_t fits = room / blk * 3 / 4;
        probe = fits > (std::size_t)c.n_layers ? c.n_layers
                                               : (int)fits;
      }
      if (probe < 1) { probe = 1; }
    }
    // Forcing the probe is what makes the cap MEASURABLE. Its whole
    // effect is on the first forward or two, so an A/B needs the two
    // arms in one binary -- otherwise the only comparison available is
    // against a different build on a different day.
    if (const char* e = std::getenv("VPIPE_H3_PROBE")) {
      const int v = std::atoi(e);
      if (v > 0) { probe = v > c.n_layers ? c.n_layers : v; }
    }
    _resid.set_per_forward_cap(probe);
    _resid.set_quiet_forwards(steps / 4 > 0 ? (steps / 4 > 3 ? 3 : steps / 4)
                                            : 1);
    if (_mc->session() != nullptr) {
      _mc->session()->info(fmt(
          "MetalMiniMaxH3Transformer: residency probe {} blocks of {} "
          "({} MB each, {} MB reclaimable, wire budget {} MB){}",
          probe, c.n_layers,
          resident_block_bytes_() >> 20,
          _mc->memory_budget().available_physical >> 20,
          _wire.budget() >> 20,
          _wire.on()
              ? " -- uncapped, the wire budget is the gate"
              : ", doubling per healthy forward"));
    }
  }

  if (_mc->session() != nullptr) {
    _mc->session()->log_normal(fmt(
        "MetalMiniMaxH3Transformer: baked AdaLN for {} steps ({} rows) -- "
        "{} projections ({} MB of weights) replaced by {} MB of tables{}",
        schedule.size(), T, c.n_layers + 1, freed >> 20,
        adaln_table_bytes() >> 20,
        _stream_blocks ? ", and no longer streamed per step" : ""));
  }
  _baked_t = all;
  _baked_r = all_r;
  _baked_scales = std::move(scales);
  return true;
}

// ---- scratch ---------------------------------------------------------

// The scratch a forward at this geometry needs, in bytes.
//
// It IS a second opinion about ensure_scratch_ -- the two list the same
// buffers separately -- so what keeps them honest is
// minimax_h3_dit.scratch_estimate_matches_allocation, which allocates at
// a real geometry and compares this against scratch_resident_bytes(). Do
// not add a buffer to one without the other; the test fails loudly if you
// do, which is the point.
//
// That matters more here than it looks: at video sequence lengths this
// scratch is the single largest live allocation the model makes, ~200 KB
// PER ROW -- ~1.9 GB at the 9382-row production layout and ~3.9 GB at 19k
// rows. An estimator that quietly under-reports is how a preflight passes
// and the machine then thrashes, and on a 16 GB box thrashing is not an
// OOM kill, it is a watchdog kernel panic.
//
// The dequant scratch is counted too. It is allocated lazily inside
// gemm_mma_ rather than here, but it is just as resident and just as
// large (the widest projection: 2*ffn x hidden = 308 MB at the released
// config), so leaving it out would understate the peak by that much.
namespace {

// elems is in ELEMENTS of `esz` bytes; one row of the table per buffer
// ensure_scratch_ allocates.
struct ScratchItem { std::size_t mul_seq, mul_text, mul_t, esz; };

// Elements per row of the ATTENTION ARENA: qh|kh|vh|oh|ob end to end,
// with `ff` aliased over the whole of it. The five are dead before the
// FF writes, so what has to be held is the WIDER of the two uses.
//
// max(), not 5*I: nothing guarantees 2*ffn fits inside five inner()s on
// a config this file has not seen. Where it does not, the arena is the
// ff width and the attention buffers sit inside it instead.
std::size_t
attn_arena_elems_(const MetalMiniMaxH3Transformer::Config& c, bool narrow_ff)
{
  const std::size_t I  = (std::size_t)c.inner();
  const std::size_t ff = narrow_ff ? 3 * I : 2 * (std::size_t)c.ffn;
  // ...+ hidden, because `proj` also lives here, parked past ff. It is
  // written only by the FINAL layer -- final norm, modulate, then the
  // video/audio output projections read it -- so it is dead for the
  // whole block loop, and everything else in this arena is dead by the
  // time it is written. Placing it PAST ff rather than at 0 costs
  // nothing on the released config (34048 still under 5*inner) and
  // means the two can never collide even if ff's live range grows.
  return std::max<std::size_t>(5 * I, ff + (std::size_t)c.hidden);
}

// Elements per row of `qkv`: the fused projection's 3 x inner, and the
// feed-forward's SwiGLU output (ffn) after it -- the one buffer free and
// wide enough on the released config (21,504 against 14,336), but not on
// every config: a rank of a split DiT given a narrow share of heads and a
// wide one of the feed-forward (or a test model of H3's ffn at a narrow
// width) had its SwiGLU write past the buffer.
std::size_t
qkv_elems_(const MetalMiniMaxH3Transformer::Config& c)
{
  return std::max<std::size_t>(3 * (std::size_t)c.inner(),
                               (std::size_t)c.ffn);
}

std::vector<ScratchItem>
scratch_plan_(const MetalMiniMaxH3Transformer::Config& c, bool narrow_ff)
{
  const std::size_t H = (std::size_t)c.hidden;
  const std::size_t rot_half = (std::size_t)(3 * c.rope_freq_dim);
  return {
      {rot_half, 0, 0, sizeof(float)},           // rcos
      {rot_half, 0, 0, sizeof(float)},           // rsin
      {H, 0, 0, 2}, {H, 0, 0, 2},                // x, nm (proj is in the arena)
      {qkv_elems_(c), 0, 0, 2},                  // qkv, then the SwiGLU's
      // qh|kh|vh|oh|ob and ff, one arena (see attn_arena_elems_).
      {attn_arena_elems_(c, narrow_ff), 0, 0, 2},
      {0, H, 0, 2},                              // txt
      {0, 0, (std::size_t)c.time_dim, 2},        // temb
      {0, 0, (std::size_t)c.adaln_out(), 2},     // mod
      {0, 0, 2 * H, 2},                          // fmod
      {1, 0, 0, sizeof(int)},                    // adaln_idx
      {1, 0, 0, sizeof(int)},                    // tstep_idx
  };
}

}  // namespace

std::size_t
MetalMiniMaxH3Transformer::scratch_bytes(const Config& c, int seq, int n_text,
                                         int n_t, bool with_dequant,
                                         bool narrow_ff,
                                         std::size_t arena_floor, int band,
                                         std::size_t widen)
{
  if (seq <= 0) { return 0; }
  const std::size_t S = (std::size_t)seq;
  const std::size_t T = (std::size_t)(n_text > 0 ? n_text : 0);
  // _w_deq is grown to the WIDEST projection that actually reaches
  // gemm_mma_, and kept.
  //
  // Only the four whose M is the SEQUENCE length count. The two
  // modulation projections are wider on paper -- the per-block AdaLN is
  // [adaln_out, time_dim] = 496 MB against fc1's 294 -- but their M is
  // the distinct-TIMESTEP count, a handful of rows, so they never clear
  // the tile minimum and always run steel. Including them over-stated
  // this by 212 MB.
  //
  // (That is also the shape of a bug this file had: gemm_mma_ once took
  // the mma path for steel routes too, and the M=2 AdaLN really did
  // dequantize 496 MB to multiply two rows. If _mma_min_m is dropped
  // below the timestep count by hand, this estimate under-states again
  // -- scratch_estimate_matches_allocation pins the default.)
  //
  // An FP8 / int8 / W4A8 weight is widened into the same scratch ahead
  // of EVERY route, on every GPU, the AdaLN's included: `widen` is that.
  const auto dequant = [&]() -> std::size_t {
    const std::size_t H = (std::size_t)c.hidden;
    const std::size_t I = (std::size_t)c.inner();
    const std::size_t F = (std::size_t)c.ffn;
    const std::size_t four =
        with_dequant ? std::max({3 * I * H, H * I, 2 * F * H, H * F}) * 2
                     : 0;
    return std::max(four, widen);
  };
  if (band > 0 && band < seq) {
    // The banded layout (ensure_scratch_): per row of the sequence the
    // rope tables, x, qh | kh | vh and the two indices; per row of a band
    // nm, qkv and ob | oh | qb or ff, the wider; proj lies over qh.
    const std::size_t B = (std::size_t)band;
    const std::size_t H = (std::size_t)c.hidden;
    const std::size_t I = (std::size_t)c.inner();
    const std::size_t rot_half = (std::size_t)(3 * c.rope_freq_dim);
    const std::size_t N = (std::size_t)(n_t > kTimestepSlots
                                            ? n_t
                                            : kTimestepSlots);
    const std::size_t ff = narrow_ff ? 3 * I : 2 * (std::size_t)c.ffn;
    std::size_t b = S * (2 * rot_half * 4 + H * 2 + 2 * sizeof(int));
    // The arena: qh | kh | vh and a band's tail, or proj's [seq, H] over
    // it where that is wider (a narrow rank of a split DiT).
    b += std::max(S * 3 * I + B * std::max(3 * I, ff), S * H) * 2;
    b += B * (H + qkv_elems_(c)) * 2;
    b += T * H * 2 + N * ((std::size_t)c.time_dim + c.adaln_out() + 2 * H) * 2;
    // A rank's partials and sums in flight (_tp_part, _tp_recv), and the
    // text refiner's partial and sum (_tp_send, _tp_others): the prompt's
    // rows, or a band of them where it is longer (text_band_rows).
    if (c.tp.active()) {
      const int tb = text_band_rows(c, (int)T, band);
      b += 8 * B * H * 2 + 2 * (tb > 0 ? (std::size_t)tb : T) * H * 2;
    }
    // Flash's low-rank x A^T, a band's rows (kFlashRankBound).
    if (c.flash) { b += B * (std::size_t)kFlashRankBound * 2; }
    return b + dequant();
  }
  // THE SLOT FLOOR, applied HERE and not left to the caller. The scratch
  // allocates max(n_t, kTimestepSlots) timestep slots so that the key in
  // ensure_scratch_ settles on the first forward instead of moving on the
  // second -- and an estimate that took `n_t` at face value would report
  // less than was allocated for every caller who passes the count it
  // actually has. generate-video already passes kTimestepSlots, so its
  // preflight was right by hand; nothing else was, and a preflight that
  // is right only when the caller knows to lie about its argument is one
  // rebuild away from being wrong again.
  const std::size_t N = (std::size_t)(n_t > kTimestepSlots
                                          ? n_t
                                          : kTimestepSlots);
  std::size_t total = 0;
  for (const ScratchItem& it : scratch_plan_(c, narrow_ff)) {
    total += (S * it.mul_seq + T * it.mul_text + N * it.mul_t) * it.esz;
  }
  // The arena is grown to hold the VDN branch's scratch when there is
  // one, so what the branch costs is the OVERSHOOT and not its size.
  // Zero at both geometries measured -- the attention's five [seq,
  // inner] windows are wider per row than the branch's whole scratch --
  // and this term is what says so when a geometry comes along where
  // they are not.
  const std::size_t arena = S * attn_arena_elems_(c, narrow_ff) * 2;
  if (arena_floor > arena) { total += arena_floor - arena; }
  // A rank whose sequence is too short to band exchanges whole blocks:
  // their partial and sum (_tp_send, _tp_others), the refiner's within.
  if (c.tp.active()) {
    total += 2 * std::max(S, T) * (std::size_t)c.hidden * 2;
  }
  // Flash's low-rank x A^T (_s.lr), from the config alone: the widest
  // pair either release carries is q|k|v's banded 3 x 1664.
  if (c.flash) { total += S * (std::size_t)kFlashRankBound * 2; }
  total += dequant();
  return total;
}

int
MetalMiniMaxH3Transformer::band_rows(const Config& c, int seq)
{
  int band = kBandRows;
  if (const char* e = std::getenv("VPIPE_H3_BAND_ROWS")) {
    // Whole multiples of the widest query tile, so every band starts on
    // a tile the whole sequence's attention would start one on too.
    band = std::max(0, std::atoi(e)) / 128 * 128;
  }
  // A rank's floor: no band but the last shorter (0 off a rank).
  int tp_floor = 0;
  if (c.tp.active()) {
    // A RANK OF A SPLIT DiT bands to overlap its exchanges: a band's
    // partial crosses while the GPU attends the next band and runs the
    // feed-forward of the one before, so what stays exposed is about one
    // band's exchange a block -- the more bands, the less, each band's
    // GEMMs and attention the shorter for it.
    int parts = 8;
    const char* forced = std::getenv("VPIPE_H3_TP_BANDS");
    if (forced != nullptr) { parts = std::atoi(forced); }
    if (parts < 2) { return 0; }
    // The share's own floor (tp_extra::kMinBandRows, both ranks alike),
    // else the model's; a count forced by hand is that count, no floor.
    tp_floor = kTpMinBand;
    if (forced != nullptr) {
      tp_floor = 128;
    } else if (c.tp.extra.is_object() &&
               c.tp.extra.as_object().contains(tp_extra::kMinBandRows)) {
      tp_floor = std::max<int>(
          128,
          (int)c.tp.extra.as_object().at(tp_extra::kMinBandRows).as_int(
              tp_floor) / 128 * 128);
    }
    const int want = ((seq + parts - 1) / parts + 127) / 128 * 128;
    band = std::min(band, std::max(want, tp_floor));
  }
  if (band <= 0 || seq < 2 * band) { return 0; }
  // THE ANE TIERS keep a whole model's blocks whole. A RANK bands with
  // them or without: its bands are the pair's exchange pattern, so they
  // follow its rows and its share's floor alone -- never this host's ANE,
  // which its plan may refuse, or a clip drop (disable_ane), while the
  // peer's runs. The ANE takes its share of each band's rows instead
  // (block_banded), at a chunk the band holds (ane_chunk_for_).
  if (!c.tp.active() && (c.ane_ffn || c.ane_qkv)) { return 0; }
  // BALANCED BANDS: every band but the last takes `step` rows (at most
  // `band`, a whole number of query tiles), the last the rest -- never
  // more than step, so the band-sized scratch and the two banded
  // pipelines (full, last) hold. Cutting `band` rows until the sequence
  // ran out left whatever remained: 4,120 rows in bands of 1,024 left a
  // 24-row last band, and a band that short is not computed as the
  // whole sequence's rows are -- the matrix-core GEMMs (the adapter's
  // included) start at 64 rows, int8 at 1,024, and the route tuner and
  // the int8 split key their answers on row buckets up to 4,096. So the
  // last band must clear all of those (half a band, for a small band).
  // At the default band that holds to ~250k rows; past it the split
  // with the longest last band is taken -- correct, if a few rows then
  // round as a short band's do.
  // A rank's floor is the same on every rank: its own tuner's ceiling
  // could cut its bands apart from its peer's.
  const int floor =
      c.tp.active() ? band / 2
                    : std::min(std::max(tune_ceiling_(), 4096), band / 2);
  const int n0 = (seq + band - 1) / band;
  int best = 0;
  int best_last = 0;
  for (int n = n0; n < n0 + 16; ++n) {
    const int step = ((seq + n - 1) / n + 127) / 128 * 128;
    const int last = seq - (n - 1) * step;
    if (step > band || last <= 0 || step < tp_floor) { continue; }
    if (last >= floor) { return step; }
    if (last > best_last) {
      best = step;
      best_last = last;
    }
  }
  // A RANK'S FLOOR HOLDS where an eighth of the sequence is shorter than
  // it: balanced at `band`, the bands came out under it (4,700 rows at a
  // floor of 2,304: three of 1,664), so the rank takes fewer, each at
  // least the floor and under twice it (two of 2,432). Nothing fits --
  // a sequence under two floors -- and it exchanges whole blocks.
  for (int n = tp_floor > 0 ? seq / tp_floor : 0; best == 0 && n >= 2;
       --n) {
    const int step = ((seq + n - 1) / n + 127) / 128 * 128;
    const int last = seq - (n - 1) * step;
    if (last <= 0) { continue; }
    if (last >= floor) { return step; }
    if (last > best_last) {
      best = step;
      best_last = last;
    }
  }
  return best;
}

int
MetalMiniMaxH3Transformer::text_band_rows(const Config& c, int n_text,
                                          int band)
{
  if (band <= 0 || n_text <= band) { return 0; }
  // Balanced as band_rows' bands are, for the same reasons: a short last
  // band would take another GEMM route, int8 floor or tuner bucket than
  // the whole prompt's rows do. The floor is band_rows' own.
  const int floor =
      c.tp.active() ? band / 2
                    : std::min(std::max(tune_ceiling_(), 4096), band / 2);
  const int n0 = (n_text + band - 1) / band;
  int best = band;
  int best_last = 0;
  for (int n = n0; n < n0 + 16; ++n) {
    const int step = ((n_text + n - 1) / n + 127) / 128 * 128;
    const int last = n_text - (n - 1) * step;
    if (step > band || last <= 0) { continue; }
    if (last >= floor) { return step; }
    if (last > best_last) {
      best = step;
      best_last = last;
    }
  }
  return best;
}

int
MetalMiniMaxH3Transformer::band_for(const Config& c, int seq, int n_text)
{
  const int band = band_rows(c, seq);
  // A RANK cuts the bands its peer cuts, and a peer whose release runs a
  // prompt longer than its band whole exchanges whole blocks: a rank
  // bands such a prompt only when its share says both may
  // (tp_extra::kPromptBands, stated alike to every rank).
  if (band > 0 && n_text > band && c.tp.active()) {
    const bool told =
        c.tp.extra.is_object() &&
        c.tp.extra.as_object().contains(tp_extra::kPromptBands) &&
        c.tp.extra.as_object().at(tp_extra::kPromptBands).as_bool(false);
    if (!told) { return 0; }
  }
  return band;
}

int
MetalMiniMaxH3Transformer::whole_rows_max(const Config& c, bool vdn)
{
  // Every pass of the whole block addresses its activations in 64 bits
  // or, one thread an element, in row bands of elt_rows() -- the
  // feed-forward's [rows, 2 x ffn] and [rows, ffn], the q|k|v, the
  // attention output, the residual stream. What still counts in 32 bits
  // is VDN's branch: the fused q|k|v at row * 3 x inner, unsigned.
  long long rows = (long long)INT32_MAX / std::max(1, c.hidden);
  if (vdn) {
    rows = std::min(rows, (long long)UINT32_MAX /
                              (3LL * std::max(1, c.inner())));
  }
  return (int)rows;
}

int
MetalMiniMaxH3Transformer::elt_rows(int width)
{
  int rows = INT32_MAX / std::max(1, width);
  if (const char* e = std::getenv("VPIPE_H3_ELT_ROWS")) {
    const int r = std::atoi(e);
    if (r > 0) { rows = std::min(rows, r); }
  }
  return rows;
}

std::size_t
MetalMiniMaxH3Transformer::scratch_resident_bytes() const
{
  // A rank's exchange buffers with them: per-forward scratch as much as
  // the rest, sized by the same geometry (scratch_bytes counts them).
  const metal_compute::SharedBuffer* all[] = {
      &_s.rcos, &_s.rsin, &_s.x, &_s.nm, &_s.qkv, &_s.attn,
      &_s.txt, &_s.temb, &_s.mod,
      &_s.fmod, &_s.adaln_idx, &_s.tstep_idx,
      &_tp_send, &_tp_others, &_tp_part[0], &_tp_part[1], &_tp_part[2],
      &_tp_part[3], &_tp_recv[0], &_tp_recv[1], &_tp_recv[2],
      &_tp_recv[3]};
  std::size_t total = 0;
  for (const metal_compute::SharedBuffer* b : all) { total += b->byte_size(); }
  return total;
}

std::size_t
MetalMiniMaxH3Transformer::release_forward_scratch()
{
  end_tp_generation();
  std::size_t freed = scratch_resident_bytes() + _w_deq.byte_size() +
                      _cr_codes.byte_size();
  for (const auto* sol : {_sol.get(), _sol_tail.get()}) {
    if (sol != nullptr) { freed += sol->resident_bytes(); }
  }
  for (const auto& sol : _vm_sols) { freed += sol->resident_bytes(); }
  for (metal_compute::SharedBuffer* b :
       {&_vm_qr, &_vm_or, &_vm_kr, &_vm_vr, &_vm_sol_arena, &_vm_p_glob}) {
    freed += b->byte_size();
    *b = metal_compute::SharedBuffer{};
  }
  // The video attention map's block list and table: rebuilt at the next
  // forward that runs a map (ensure_video_map_ sees no geometry).
  freed += video_map_held_bytes();
  for (metal_compute::SharedBuffer* b :
       {&_vm_qb_off, &_vm_qb_blocks, &_vm_table, &_vm_sp_bounds}) {
    *b = metal_compute::SharedBuffer{};
  }
  _vm_seq = -1;
  _vm_map.clear();
  _vm_runs.clear();
  // The rows outside the video's parameters lived in _vm_p_glob: written
  // again with its pipeline at the next forward.
  _attn_vm_glob_tag = -1;
  if (_sage) { freed += _sage->private_held(); }
  if (_spark) {
    freed += _spark->resident_bytes();
    _spark->release_scratch();
  }
  // The windows over the arena first, as ensure_scratch_ takes them back:
  // each holds it alive.
  if (_vdn) { _vdn->set_arena(metal_compute::SharedBuffer{}); }
  if (_sage) {
    _sage->set_arena(metal_compute::SharedBuffer{},
                     metal_compute::SharedBuffer{});
    // A banded forward lent it nothing, and then the call above keeps
    // what it allocated of its own: given back here, as counted above.
    _sage->release_scratch();
  }
  if (_sol) {
    _sol->set_arena(metal_compute::SharedBuffer{},
                    metal_compute::SharedBuffer{});
  }
  if (_sol_tail) {
    _sol_tail->set_arena(metal_compute::SharedBuffer{},
                         metal_compute::SharedBuffer{});
  }
  for (auto& o : _vm_sols) {
    o->set_arena(metal_compute::SharedBuffer{},
                 metal_compute::SharedBuffer{});
  }
  // The map's Sol objects, rebuilt at the next forward that runs them.
  _vm_sols.clear();
  // Sol's prepared keys are its own, not the arena's.
  for (auto* sol : {_sol.get(), _sol_tail.get()}) {
    if (sol != nullptr) { sol->release_prepared_keys(); }
  }
  _vdn_proj = metal_compute::SharedBuffer{};
  _s = Scratch{};
  for (metal_compute::SharedBuffer* b :
       {&_tp_send, &_tp_others, &_tp_part[0], &_tp_part[1], &_tp_part[2],
        &_tp_part[3], &_tp_recv[0], &_tp_recv[1], &_tp_recv[2],
        &_tp_recv[3]}) {
    *b = metal_compute::SharedBuffer{};
  }
  // And the GEMMs' grow-only scratch: the dequant / widening matrix (the
  // widest projection, ~300 MB), a native W4A8 weight's int8 codes, and
  // the int8 context's activation, weight and split-K buffers -- all made
  // again at the next GEMM that needs them.
  _w_deq = metal_compute::SharedBuffer{};
  _cr_codes = metal_compute::SharedBuffer{};
  if (_i8) { _i8->release_scratch(); }
  // A ControlNet's stream and hint (control_scratch_bytes; booked apart
  // from scratch_bytes, as the stage books them).
  freed += _ctl_x.byte_size() + _ctl_hint.byte_size() +
           _ctl_tmp.byte_size();
  for (const auto& b : _ctl_more_x) { freed += b.byte_size(); }
  _ctl_x = metal_compute::SharedBuffer{};
  _ctl_hint = metal_compute::SharedBuffer{};
  _ctl_tmp = metal_compute::SharedBuffer{};
  _ctl_more_x.clear();
  return freed;
}

std::size_t
MetalMiniMaxH3Transformer::dequant_scratch_bytes() const
{
  return _w_deq.byte_size();
}

std::size_t
MetalMiniMaxH3Transformer::block_bytes_(const Block& b)
{
  const metal_compute::SharedBuffer* all[] = {
      &b.n1, &b.n2, &b.qn, &b.kn,
      &b.qkv.w, &b.qkv.b, &b.qkv.codes, &b.qkv.scales, &b.qkv.qbias,
      &b.out.w, &b.out.b, &b.out.codes, &b.out.scales, &b.out.qbias,
      &b.fc1.w, &b.fc1.b, &b.fc1.codes, &b.fc1.scales, &b.fc1.qbias,
      &b.fc2.w, &b.fc2.b, &b.fc2.codes, &b.fc2.scales, &b.fc2.qbias,
      &b.adaln.w, &b.adaln.b, &b.adaln.codes, &b.adaln.scales,
      &b.adaln.qbias,
      &b.qkv.f8_scale, &b.out.f8_scale, &b.fc1.f8_scale, &b.fc2.f8_scale,
      &b.adaln.f8_scale, &b.qkv.cscales, &b.out.cscales, &b.fc1.cscales,
      &b.fc2.cscales, &b.adaln.cscales,
      &b.qkv.f8_srel, &b.out.f8_srel, &b.fc1.f8_srel, &b.fc2.f8_srel,
      &b.qkv.f8_cb, &b.out.f8_cb, &b.fc1.f8_cb, &b.fc2.f8_cb,
      &b.qkv.f8_pq, &b.out.f8_pq, &b.fc1.f8_pq, &b.fc2.f8_pq};
  std::size_t n = 0;
  for (const metal_compute::SharedBuffer* p : all) { n += p->byte_size(); }
  return n;
}

// How much of the RESIDENT set is still in RAM.
//
// Every held block, but sampled inside each buffer: a pin either holds
// or it does not, so every 64th page finds it, and at 16 KB pages that
// is one byte of vector per megabyte examined. The pinned prefix counts
// too -- it is the part whose eviction hurts most, since nothing will
// ever re-admit it.
void
MetalMiniMaxH3Transformer::resident_pages_(std::size_t* examined,
                                           std::size_t* incore,
                                           std::size_t* paged_out) const
{
  *examined = 0;
  *incore = 0;
  if (paged_out != nullptr) { *paged_out = 0; }
  for (const Block& b : _blocks) {
    const metal_compute::SharedBuffer* all[] = {
        &b.qkv.w, &b.qkv.codes, &b.out.w, &b.out.codes,
        &b.fc1.w, &b.fc1.codes, &b.fc2.w, &b.fc2.codes,
        &b.adaln.w, &b.adaln.codes};
    for (const metal_compute::SharedBuffer* p : all) {
      if (p->byte_size() == 0) { continue; }
      // A WIRED BUFFER CANNOT HAVE LEFT RAM, so asking is spending the
      // walk to be told what mlock already guarantees. Skipped PER
      // BUFFER rather than per block, because wire_block_ stops at the
      // first refusal and leaves the rest of that block unwired -- the
      // remainder is exactly what still needs measuring.
      //
      // With everything wired `examined` stays 0, and the caller reads
      // that as "no evidence" rather than as a shortfall (it tests
      // examined > 0 first), which is the correct answer: there is
      // nothing this walk could have found.
      //
      // Worth the branch: the walk costs ~57 ms per 4.3 GB, so a fully
      // wired 35 GB stack would pay ~460 ms per look for a guaranteed
      // answer.
      if (p->is_wired()) { continue; }
      // Nor one below the pool's minimum: never wired, heap-owned pages
      // that read partly out of RAM for reasons unrelated to this block.
      // See GenerativeModelManager::pool_wirable.
      if (!GenerativeModelManager::pool_wirable(*p)) { continue; }
      const auto r = p->page_residency(64);
      if (!r.valid) { continue; }
      *examined += r.examined;
      *incore += r.incore;
      if (paged_out != nullptr) { *paged_out += r.paged_out; }
    }
  }
}

bool
MetalMiniMaxH3Transformer::linear_matches_(WeightSet& ws,
                                           const std::string& nm,
                                           const Linear& l) const
{
  const MetalLlamaWeights& src = ws.src();
  // Stored in pieces: FP8 exactly when assemble_ would make it FP8 --
  // every piece FP8 of one format -- and never quantized.
  if (const auto parts = minimax_h3::assembled_parts(src, nm);
      !parts.empty()) {
    fp8::Format f = fp8::Format::kNone;
    bool all = true;
    for (const auto& p : parts) {
      const fp8::Weight* fw = _f8.find(p.layer + ".weight");
      if (fw == nullptr || fw->format == fp8::Format::kI8 ||
          fw->format == fp8::Format::kNVFP4 ||
          (f != fp8::Format::kNone && fw->format != f)) {
        all = false;
      } else {
        f = fw->format;
      }
    }
    return !l.quantized && (all ? l.f8 == f : !l.is_fp8());
  }
  const auto* si = src.info(nm + ".scales");
  const auto* ci = src.info(nm + ".weight");
  if (ci == nullptr) { return false; }
  if (const fp8::Weight* fw = _f8.find(nm + ".weight"); fw != nullptr) {
    return l.is_fp8() && l.f8 == fw->format &&
           l.f8_scale.empty() == fw->scale.empty() &&
           l.f8_per_row == fw->per_row && l.f8_rot == fw->rot_group &&
           l.f8_qgroup == fw->qgroup &&
           l.f8_cb.empty() == fw->codebook.empty() &&
           l.f8_nhi == fw->nibble_hi && l.f8_swz == fw->swizzled &&
           l.f8_pq.empty() == fw->pre_quant.empty();
  }
  if (l.is_fp8()) { return false; }
  const bool ckpt_quant = _quant_bits > 0 && si != nullptr &&
                          si->shape.size() == 2 && ci->shape.size() == 2;
  if (ckpt_quant != l.quantized) { return false; }
  if (!ckpt_quant) { return true; }
  // The same derivation linear_() uses, so the two cannot disagree
  // about what this Linear is.
  const long K = si->shape[1] * (long)_quant_group;
  const int bits = K > 0 ? (int)(ci->shape[1] * 32 / K) : 0;
  return ((bits == 8) ? 8 : 4) == l.bits;
}

std::size_t
MetalMiniMaxH3Transformer::resident_block_bytes_() const
{
  if (!_ws) { return 0; }
  // Block 0 stands for all of them: the stack is uniform, and the one
  // place it is not (a first or last block carrying extra) is what
  // BlockResidency's own largest-seen _block_hint corrects for once real
  // admissions start.
  const std::string pfx = blk_("blocks.", 0, "");
  std::size_t total = 0;
  for (const std::string& n : _ws->src().tensor_names()) {
    if (n.rfind(pfx, 0) != 0) { continue; }
    if (n.find("adaln") != std::string::npos) { continue; }
    // The i8x code / scale views of a Draw Things weight are the same
    // weight again (stream_sizing_alias): counted, a block read 3 bytes
    // an element where it holds 2 (dense) or 1 (token_plain).
    if (stream_sizing_alias(n)) { continue; }
    const auto* ti = _ws->src().info(n);
    if (ti != nullptr) { total += (std::size_t)ti->nbytes; }
  }
  return total;
}

std::size_t
MetalMiniMaxH3Transformer::wire_block_(Block& b, bool on)
{
  metal_compute::SharedBuffer* all[] = {
      &b.n1, &b.n2, &b.qn, &b.kn,
      &b.qkv.w, &b.qkv.b, &b.qkv.codes, &b.qkv.scales, &b.qkv.qbias,
      &b.out.w, &b.out.b, &b.out.codes, &b.out.scales, &b.out.qbias,
      &b.fc1.w, &b.fc1.b, &b.fc1.codes, &b.fc1.scales, &b.fc1.qbias,
      &b.fc2.w, &b.fc2.b, &b.fc2.codes, &b.fc2.scales, &b.fc2.qbias,
      &b.adaln.w, &b.adaln.b, &b.adaln.codes, &b.adaln.scales,
      &b.adaln.qbias,
      &b.qkv.f8_scale, &b.out.f8_scale, &b.fc1.f8_scale, &b.fc2.f8_scale,
      &b.adaln.f8_scale, &b.qkv.cscales, &b.out.cscales, &b.fc1.cscales,
      &b.fc2.cscales, &b.adaln.cscales,
      &b.qkv.f8_srel, &b.out.f8_srel, &b.fc1.f8_srel, &b.fc2.f8_srel,
      &b.qkv.f8_cb, &b.out.f8_cb, &b.fc1.f8_cb, &b.fc2.f8_cb,
      &b.qkv.f8_pq, &b.out.f8_pq, &b.fc1.f8_pq, &b.fc2.f8_pq};
  std::size_t changed = 0;
  for (metal_compute::SharedBuffer* p : all) {
    const std::size_t n = _wire.wire_one(_mc, *p, on);
    // A buffer that would not wire for a reason of its own -- too small to
    // be a pool question, or its own mlock property -- leaves the pool able
    // to take the next: go on. Only a pool that can no longer take it STOPS
    // the block, keeping what is already wired rather than unwinding it: a
    // partly wired block is partly protected, and giving it back means
    // competing for it again against a pool that just said no.
    if (on && n == 0 && p->byte_size() > 0 && !p->is_wired() &&
        _wire.refused(_mc, *p)) {
      break;
    }
    changed += n;
  }
  return changed;
}

std::vector<metal_compute::SharedBuffer*>
MetalMiniMaxH3Transformer::scratch_buffers_()
{
  // The ARENA, not its windows: subview() handles are explicitly not
  // wirable, and wiring the one allocation covers all six of them.
  return {&_s.rcos, &_s.rsin, &_s.x, &_s.nm, &_s.qkv, &_s.attn,
          &_s.txt, &_s.temb,
          &_s.mod, &_s.fmod, &_s.adaln_idx, &_s.tstep_idx, &_s.lora,
          &_s.lr};
}

// Wire the TRUNK and the SCRATCH -- everything this model holds that is
// not a streamed block.
//
// They belong in the pool ahead of the blocks, not after: a resident
// block is an optimisation the model can shed and stream instead, while
// the scratch is what a forward cannot proceed without and the trunk is
// read on every block of every forward. Protecting the optional half
// first is how a run ends up with 32 GB of wired blocks beside an
// activation buffer the compressor is free to take.
std::size_t
MetalMiniMaxH3Transformer::wire_fixed_(bool on)
{
  std::size_t changed = 0;
  for (metal_compute::SharedBuffer* b : scratch_buffers_()) {
    changed += _wire.wire_one(_mc, *b, on);
  }
  // The TRUNK: everything the weight set cached for this model, which
  // for a streaming DiT is the non-block tensors it holds for the whole
  // run. Read on every block of every forward and never shed, so it has
  // a better claim on the pool than any single resident block does.
  if (_ws) {
    _ws->for_each_weight([&](metal_compute::SharedBuffer& b) {
      changed += _wire.wire_one(_mc, b, on);
    });
  }
  return changed;
}

// Evict from the TAIL down, so what remains stays a contiguous prefix.
// In a cyclic scan every block is worth the same, so there is nothing
// cleverer to choose and a prefix keeps the bookkeeping trivial. The
// pinned prefix is never touched. Rescanning per call is 50 empty tests
// against a disk read, so the descending cursor this replaced bought
// nothing and could not be shared.
std::size_t
MetalMiniMaxH3Transformer::evict_tail_block_()
{
  const int floor = 0;
  for (int i = (int)_blocks.size() - 1; i >= floor; --i) {
    Block& b = _blocks[(std::size_t)i];
    const std::size_t nb = block_bytes_(b);
    if (nb == 0) { continue; }
    // What its promotion booked: the block and its adapter factors.
    const std::size_t nl = lora_layer_bytes_(i);
    const std::size_t n = nb + nl;
    // Before the buffers go: give the wiring back. Dropping a wired
    // mapping would unwire it anyway, but doing it here keeps the pool's
    // counter honest without having to infer it from destructors.
    _wire.note_unwired(wire_block_(b, false) + wire_lora_(i, false));
    b = Block{};
    drop_lora_(i);
    _lora_kept -= std::min(nl, _lora_kept);
    // Taking one out of the PINNED prefix un-pins it: that prefix was
    // sized at load against what the box was believed to hold, and a
    // measurement saying its pages are no longer in RAM is that belief
    // being wrong. The forward decides resident-or-streamed by whether
    // the slot is EMPTY, not by this count, so it simply streams now.
    return n;
  }
  return 0;
}

std::size_t
MetalMiniMaxH3Transformer::release_resident_blocks(std::size_t bytes)
{
  const std::size_t freed =
      _resid.release(bytes, [this]() -> std::size_t {
        return evict_tail_block_();
      });
  if (freed > 0 && _mc != nullptr && _mc->session() != nullptr) {
    _mc->session()->log_debug(fmt(
        "MetalMiniMaxH3Transformer: released {} MB of resident blocks "
        "({} left)", freed >> 20, _resid.count()));
  }
  return freed;
}

bool
MetalMiniMaxH3Transformer::ensure_scratch_(int seq, int n_text, int n_t,
                                           std::size_t arena_floor, int band)
{
  // KEPT IF IT IS BIG ENOUGH, not if the geometry is identical.
  //
  // `n_t` is the count of DISTINCT timesteps in one forward, and it
  // moves WITHIN a denoise -- 1 on the first step and 2 on the second,
  // because the video and audio schedules only coincide at the start.
  // Nothing about the layout depends on it: three small buffers are
  // sized by it (temb, mod, fmod -- a few hundred KB between 1 and 2)
  // and every kernel dispatches over the forward's own count. So a
  // rebuild for a larger n_t rebuilt every activation buffer in the
  // model to grow three of them.
  //
  // THAT IS AN OUT-OF-MEMORY AND NOT A SLOW PATH. The new set is built
  // in full before the old one is dropped, so the peak is both at once
  // -- at 99128 rows, 13 GB twice on a 24 GB box, which is exactly how
  // a 1344x768 328-frame run died at step 1 with
  // kIOGPUCommandBufferCallbackErrorOutOfMemory five minutes in.
  //
  // The floor is a MINIMUM for the same reason: an arena that already
  // clears it is not a reason to reallocate.
  // ...and a q|k|v scratch wide enough for a stream forward's staging.
  const bool qkv_fits = _s.qkv.byte_size() >= _qkv_floor_elems * 2;
  if (_s.seq == seq && _s.n_text == n_text && _s.n_t >= n_t
      && _s.band == band && _s.attn.byte_size() >= arena_floor && qkv_fits) {
    return true;
  }
  // Under a floor (set_scratch_floor), a scratch that FITS is kept, and
  // one that does not is rebuilt at the floor -- so a run that knows its
  // longest forward pays for one allocation.
  if (_scratch_floor_seq > 0) {
    if (_s.seq >= seq && _s.n_text >= n_text && _s.n_t >= n_t &&
        _s.band == band && _s.attn.byte_size() >= arena_floor && qkv_fits) {
      return true;
    }
    seq    = std::max(seq, _scratch_floor_seq);
    n_text = std::max(n_text, _scratch_floor_text);
  }
  // WHAT MOVED, and it is worth a line: this reallocates every activation
  // buffer, and at video geometry that is over 13 GB -- built in full
  // BEFORE the old set is dropped, so the peak is both at once. A
  // rebuild in the middle of a denoise is therefore not a slow path, it
  // is an out-of-memory waiting for a big enough clip.
  if (_mc != nullptr && _mc->session() != nullptr && _s.seq > 0) {
    _mc->session()->log_normal(fmt(
        "MetalMiniMaxH3Transformer: activation scratch REBUILT -- "
        "(seq {}, n_text {}, n_t {}) -> (seq {}, n_text {}, n_t {})",
        _s.seq, _s.n_text, _s.n_t, seq, n_text, n_t));
  }
  // TAKE THE ARENA BACK BEFORE ALLOCATING THE NEXT ONE. The branch
  // holds a window over it, which keeps it alive -- so a geometry
  // change that allocated first would have two arenas resident at once,
  // which is the peak this whole scheme exists to avoid.
  // `_vdn_proj` is a window over the same arena and holds it alive for
  // exactly the same reason; ensure_vdn_ rebuilds it every forward.
  if (_vdn) { _vdn->set_arena(metal_compute::SharedBuffer{}); }
  // Sol borrows two of these buffers for the length of each of its
  // calls, and its windows hold them alive; same rule.
  // Sage's windows hold the same arena alive; same rule, same reason.
  if (_sage) {
    _sage->set_arena(metal_compute::SharedBuffer{},
                     metal_compute::SharedBuffer{});
  }
  if (_sol) {
    _sol->set_arena(metal_compute::SharedBuffer{},
                    metal_compute::SharedBuffer{});
  }
  if (_sol_tail) {
    _sol_tail->set_arena(metal_compute::SharedBuffer{},
                         metal_compute::SharedBuffer{});
  }
  for (auto& o : _vm_sols) {
    o->set_arena(metal_compute::SharedBuffer{},
                 metal_compute::SharedBuffer{});
  }
  _vdn_proj = metal_compute::SharedBuffer{};
  const Config& c = _cfg;
  const std::size_t S = (std::size_t)seq, H = (std::size_t)c.hidden;
  const std::size_t I = (std::size_t)c.inner();
  auto mk = [&](std::size_t elems) { return _mc->make_shared_buffer(elems * 2); };
  Scratch s;
  s.seq = seq;
  s.n_text = n_text;
  // SLOTS, not the count this forward happens to have: sized for the
  // most a schedule can present so the key above settles on the first
  // forward instead of moving on the second. Matches the bound
  // GenerateVideoStage's preflight already sizes the box against
  // (kTimestepsUpperBound) -- the two are the same claim and a larger
  // one here would make the preflight an under-estimate.
  const int nt_alloc = n_t > kTimestepSlots ? n_t : kTimestepSlots;
  s.n_t = nt_alloc;
  const std::size_t rot_half = (std::size_t)(3 * c.rope_freq_dim);
  s.rcos = _mc->make_shared_buffer(S * rot_half * sizeof(float));
  s.rsin = _mc->make_shared_buffer(S * rot_half * sizeof(float));
  // Rows of the per-band buffers: the whole sequence's, or one band's
  // (the BANDED layout; see Scratch::band).
  const std::size_t R = band > 0 ? (std::size_t)band : S;
  s.band = band;
  s.x    = mk(S * H);
  s.nm   = mk(R * H);
  s.qkv  = mk(std::max(R * qkv_elems_(c), _qkv_floor_elems));
  // The arena, then five windows into it. subview() keeps the same
  // MTL::Buffer and carries the offset, so binding a window addresses
  // its slice with no copy -- and each window is CONTIGUOUS, which the
  // [rows, I] shapes require.
  // ...and a THIRD user, when the hybrid is on: the VDN branch carves
  // its whole scratch out of this, because the stretch it runs in --
  // after the qkv projection, before qk_norm -- is a stretch in which
  // neither the attention windows nor the FF intermediate is live. See
  // MetalVdnBranch::set_arena.
  if (band > 0) {
    // qh | kh | vh for every row, then one band's ob | oh | qb (Sol's
    // head-major output and gathered queries) with ff over them -- the
    // attention output is folded into nm before fc1 writes; the final
    // layer's proj over qh | kh, dead once the blocks are.
    const std::size_t win = S * I * 2;
    const std::size_t bw = R * I * 2;           // one band's [n, inner]
    const std::size_t ff_elems =
        R * (_ff_needs_wide ? 2 * (std::size_t)c.ffn : 3 * I);
    const std::size_t tail = std::max(3 * bw, ff_elems * 2);
    // ...and proj needs [seq, hidden] of it: 3 * inner per row holds that
    // on the released model, not on a narrow RANK of a split one (10 of
    // 56 heads: 3,840 of 5,376), whose final norm then wrote past the
    // arena -- the last rows' velocity another buffer's, then a page
    // fault.
    s.attn = _mc->make_shared_buffer(
        std::max({3 * win + tail, S * (std::size_t)H * 2, arena_floor}));
    if (s.attn.empty()) { return false; }
    s.qh   = s.attn.subview(0 * win, win);
    s.kh   = s.attn.subview(1 * win, win);
    s.vh   = s.attn.subview(2 * win, win);
    s.ob   = s.attn.subview(3 * win, bw);
    s.oh   = s.attn.subview(3 * win + bw, bw);
    s.qb   = s.attn.subview(3 * win + 2 * bw, bw);
    s.ff   = s.attn.subview(3 * win, ff_elems * 2);
    s.proj = s.attn.subview(0, S * H * 2);
  } else {
    s.attn = _mc->make_shared_buffer(std::max(
        S * attn_arena_elems_(c, !_ff_needs_wide) * 2, arena_floor));
    if (s.attn.empty()) { return false; }
    const std::size_t win = S * I * 2;          // bytes per window
    s.qh   = s.attn.subview(0 * win, win);
    s.kh   = s.attn.subview(1 * win, win);
    s.vh   = s.attn.subview(2 * win, win);
    s.oh   = s.attn.subview(3 * win, win);
    s.ob   = s.attn.subview(4 * win, win);
    // The [seq, 2*ffn] fc1 intermediate -- the single largest scratch this
    // model holds. A fused FF never writes it, so when every block is
    // interleaved it shrinks to what its OTHER user needs: tune_qmm_'s
    // destination, whose widest remaining shape is qkv's 3*inner. The
    // public scratch_bytes() still quotes the wide figure, so the stage's
    // preflight over-estimates rather than under-estimates.
    // ALIASED over the arena, from offset 0: every window above is dead by
    // the time fc1 writes this.
    const std::size_t ff_elems =
        S * (_ff_needs_wide ? 2 * (std::size_t)c.ffn : 3 * I);
    s.ff   = s.attn.subview(0, ff_elems * 2);
    // ...and `proj` past it, for the final layer alone.
    s.proj = s.attn.subview(ff_elems * 2, S * H * 2);
  }
  // The runtime LoRAs' [M, rank] intermediates, one region per SLOT so
  // two adapters do not serialise on the same rows. Rank 64 at 19k rows
  // is 2.4 MB -- the whole reason applying an adapter at runtime is
  // affordable is that this is the only extra buffer it needs, and a
  // second one is another 2.4.
  s.lora = _lora_rank_total > 0 ? mk(R * (std::size_t)_lora_rank_total)
                                : SharedBuffer{};
  _lora_scratch_rows = R;
  // A low-rank projection's x A^T (Config::flash), the widest of them.
  s.lr = _lr_rank_max > 0 ? mk(R * (std::size_t)_lr_rank_max)
                          : SharedBuffer{};
  if (_lr_rank_max > 0 && s.lr.empty()) { return false; }
  s.txt  = mk((std::size_t)n_text * H);
  s.temb = mk((std::size_t)nt_alloc * (std::size_t)c.time_dim);
  s.mod  = mk((std::size_t)nt_alloc * (std::size_t)c.adaln_out());
  s.fmod = mk((std::size_t)nt_alloc * 2 * H);
  s.adaln_idx = _mc->make_shared_buffer(S * sizeof(int));
  if (_nan_report.empty()) {
    _nan_report = _mc->make_shared_buffer(1024 * sizeof(unsigned));
  }
  s.tstep_idx = _mc->make_shared_buffer(S * sizeof(int));
  if (s.rcos.empty() || s.rsin.empty() || s.x.empty() || s.nm.empty() ||
      s.proj.empty() || s.qkv.empty() || s.qh.empty() || s.kh.empty() ||
      s.vh.empty() || s.oh.empty() || s.ob.empty() || s.ff.empty() ||
      s.txt.empty() || s.temb.empty() || s.mod.empty() || s.fmod.empty() ||
      s.adaln_idx.empty() || s.tstep_idx.empty()) {
    return false;
  }
  // UNWIRE THE OLD ONE FIRST. Destroying a wired buffer unwires it in
  // the kernel but does NOT decrement the pool's counter -- only
  // unwire_from_pool does -- so replacing the scratch on a geometry
  // change left the pool believing those bytes were still held. Every
  // change leaked a scratch's worth, and a pool that has lost budget to
  // bytes nothing holds wires less of what comes next: the resident set
  // shrinks for a reason nothing in the log names.
  //
  // Before the assignment rather than after, because after it the old
  // buffers are gone and there is nothing left to unwire.
  if (_wire.on()) {
    for (metal_compute::SharedBuffer* b : scratch_buffers_()) {
      _wire.wire_one(_mc, *b, false);
    }
  }
  _s = std::move(s);
  ++_scratch_rebuilds;
  // The new scratch is wired by the forward, which calls wire_fixed_()
  // right after this -- see the note there on why the scratch goes into
  // the pool before any block does.
  return true;
}

// ---- forward ---------------------------------------------------------

// ---- VDN-H3's hybrid attention ---------------------------------------

bool
MetalMiniMaxH3Transformer::attach_linear_branch(const std::string& dir,
                                                std::string* err)
{
  auto fail = [&](const std::string& what) {
    if (err != nullptr) { *err = what; }
    return false;
  };
  if (!minimax_h3::vdn::load_config(dir, &_vdn_cfg, err)) { return false; }
  if (!_vdn_cfg.supported(err)) { return false; }

  // THROUGH THE MANAGER, like every other checkpoint: the linear branch
  // is a separate 4.28 GB safetensors next to this model's, and a set
  // opened privately here would be invisible to the only thing with a
  // session-wide view of memory.
  std::shared_ptr<WeightSet> ws =
      open_weight_set(dir + "/linear_branch",
                      _mc != nullptr ? _mc->session() : nullptr);
  if (!ws) { return fail("cannot open " + dir + "/linear_branch"); }

  minimax_h3::MetalVdnBranch::Dims dims;
  dims.heads    = _cfg.n_heads;
  dims.head_dim = _cfg.head_dim;
  dims.hidden   = _cfg.hidden;
  dims.n_layers = _cfg.n_layers;
  dims.matrix_cores = _mc != nullptr && _mc->supports_matrix_cores();
  std::unique_ptr<minimax_h3::MetalVdnBranch> br =
      minimax_h3::MetalVdnBranch::load(ws, _mc, _vdn_cfg, dims, err);
  if (!br) { return false; }

  // The windowed softmax. Refused, the hybrid is not merely slower --
  // the linear half carries the window's complement and would double
  // count everything -- so this is a load failure and not a fallback.
  _fn_sdpa_spans = _lib_sdpa.function("sdpa_spans_f16");
  if (!_fn_sdpa_spans.valid()) {
    return fail("sdpa_spans_f16 did not validate");
  }
  // THE BRANCH FOLLOWS THE DiT. If this stack streams its own blocks it
  // is because the box could not hold them, and adding 4.28 GB of branch
  // beside it would undo the decision that was just made -- so the
  // branch streams too, and its blocks are released after the same
  // per-block commit the DiT's are. A resident stack keeps both.
  br->set_stream_blocks(_stream_blocks);
  _vdn = std::move(br);
  _vdn->set_flops(&_flops);   // credited at this model's commits
  if (_mc->session() != nullptr) {
    _mc->session()->log_debug(fmt(
        "MetalMiniMaxH3Transformer: VDN hybrid attention attached ({} "
        "blocks, window radius {} chunk {})",
        _cfg.n_layers, _vdn_cfg.radius, _vdn_cfg.chunk));
  }
  return true;
}

// The per-forward VDN state: the window as CSR spans, and the two
// buffers the readout passes through.
//
// Rebuilt only when the geometry moves. The spans are a few hundred
// kilobytes but building them walks every (query frame, key frame)
// pair, and a denoise loop asks the same question 50 times a step.
int
MetalMiniMaxH3Transformer::forward_band(int seq, int n_text) const
{
  // The forward's own rule (see where it decides), less what only a
  // request says (streaming attention).
  if (_vdn || !_steel_ok || !_fn_trope_band.valid() ||
      (_fused_attn & kFusedAttnQkv) != 0 ||
      (_fused_attn & kFusedAttnOut) == 0) {
    return 0;
  }
  return band_for(_cfg, seq, n_text);
}

double
MetalMiniMaxH3Transformer::sol_kept_fraction() const
{
  if (!_sol) { return -1.0; }
  const long long layers = _cfg.n_layers - _cfg.sol.dense_layers;
  const long long tot =
      _sol_routed_total > 0
          ? _sol_routed_total
          : _sol->total_blocks() * (layers > 0 ? layers : 1);
  const long long got = sol_kept_now_();
  return tot > 0 && got > 0 ? (double)got / (double)tot : -1.0;
}

std::size_t
MetalMiniMaxH3Transformer::sol_held_bytes() const
{
  std::size_t n = 0;
  for (const MetalSolAttention* o : {_sol.get(), _sol_tail.get()}) {
    if (o != nullptr) {
      n += o->resident_bytes() + MetalSolAttention::pinned_bytes();
    }
  }
  if (_spark) { n += _spark->resident_bytes(); }
  // Under a video attention map: an object a run, the shared arena and
  // the gathered operands.
  for (const auto& o : _vm_sols) {
    n += o->resident_bytes() + MetalSolAttention::pinned_bytes();
  }
  for (const metal_compute::SharedBuffer* b :
       {&_vm_qr, &_vm_or, &_vm_kr, &_vm_vr, &_vm_sol_arena, &_vm_p_glob}) {
    n += b->byte_size();
  }
  return n;
}

std::size_t
MetalMiniMaxH3Transformer::video_map_held_bytes() const
{
  std::size_t n = 0;
  for (const metal_compute::SharedBuffer* b :
       {&_vm_qb_off, &_vm_qb_blocks, &_vm_table, &_vm_sp_bounds}) {
    n += b->byte_size();
  }
  return n;
}

std::size_t
MetalMiniMaxH3Transformer::sage_held_bytes() const
{
  return _sage ? _sage->private_held() : 0;
}

// What one Spark call ran, counted: the exact half (each sparse query's
// kept blocks plus every exact key), the summary half (a key a block),
// and the dense rows over every key.
void
MetalMiniMaxH3Transformer::spark_count_(int heads, int tokens, int n,
                                        int hd)
{
  const long long nb = n / spark::kBlock;
  const long long P = nb * spark::kBlock, T = tokens;
  const long long kk = spark::topk_count(_spark_fwd.topk_ratio, (int)nb);
  const long long pairs = P * (kk * spark::kBlock + (T - P) + nb) +
                          (T - P) * T;
  _flops.attention(heads, pairs, hd);
  _spark_exact += (long long)heads * nb * kk;
  _spark_total += (long long)heads * nb * nb;
}

std::size_t
MetalMiniMaxH3Transformer::spark_scratch_bytes(int seq, int video_rows) const
{
  // forward()'s own condition (spark_on): a forward that stays dense
  // allocates nothing for Spark.
  if (!_spark || seq <= 0 || _cfg.spark.dense_layers >= _cfg.n_layers ||
      seq < _cfg.spark.min_tokens ||
      !MetalSparkAttention::supports(seq, seq - video_rows, video_rows,
                                     _cfg.head_dim)) {
    return 0;
  }
  return MetalSparkAttention::scratch_bytes(_cfg.n_heads, seq, video_rows,
                                            _cfg.head_dim,
                                            _spark->uses_matrix_cores());
}

std::size_t
MetalMiniMaxH3Transformer::sol_scratch_bytes(int seq, int n_text) const
{
  if (!_sol || seq <= 0) { return 0; }
  // The same condition forward() applies: every layer dense means the
  // routed path is never reached and nothing is allocated for it.
  if (_cfg.sol.dense_layers >= _cfg.n_layers) { return 0; }
  const std::size_t I = (std::size_t)_cfg.inner();
  const int band = forward_band(seq, n_text);
  if (band > 0) {
    // Two objects, a band's calls each, lent the band's qkv buffer.
    const std::size_t lend = (std::size_t)band * 3 * I * 2;
    std::size_t n = MetalSolAttention::band_private_bytes(
        _cfg.n_heads, _cfg.n_heads, band, seq, _cfg.head_dim,
        _cfg.sol.key_block, _sol->uses_matrix_cores(), lend, 0);
    if (seq % band != 0) {
      n += MetalSolAttention::band_private_bytes(
          _cfg.n_heads, _cfg.n_heads, seq % band, seq, _cfg.head_dim,
          _cfg.sol.key_block, _sol->uses_matrix_cores(), lend, 0);
    }
    // ...and the layer's keys, summarised once for every band's call
    // (MetalSolAttention::prepare_keys): the first object's own.
    n += MetalSolAttention::prepared_keys_bytes(
        _cfg.n_heads, seq, _cfg.head_dim, _cfg.sol.key_block);
    return n;
  }
  const std::size_t win = (std::size_t)seq * I * 2;
  return MetalSolAttention::private_bytes(
      _cfg.n_heads, seq, _cfg.head_dim, _cfg.sol.key_block,
      _sol->uses_matrix_cores(), 3 * win, win);
}

std::size_t
MetalMiniMaxH3Transformer::sage_lend_bytes_(int seq) const
{
  if (seq <= 0) { return 0; }
  // SOL TAKES `_s.qkv` WHENEVER IT IS ON -- three attention windows of
  // it, which at video geometry is the whole thing -- and the fused
  // attention spellings READ q/k/v out of it in place, so a Sage carve
  // there would be quantizing the buffer the attention is reading.
  // Spare in exactly one case, and this is the only place that says so.
  const bool sol_on = (bool)_sol && _cfg.sol.dense_layers < _cfg.n_layers;
  if (sol_on || (_fused_attn & kFusedAttnQkv) != 0) { return 0; }
  return 3 * (std::size_t)seq * (std::size_t)_cfg.inner() * 2;
}

std::size_t
MetalMiniMaxH3Transformer::sage_scratch_bytes(int seq, int n_text,
                                              bool video_map) const
{
  if (!_sage || seq <= 0) { return 0; }
  // The same condition forward() applies: every layer dense means the
  // int8 path is never reached and nothing is allocated for it.
  if (_cfg.sage.dense_layers >= _cfg.n_layers) { return 0; }
  // H3 is MHA, so the KV head count is the query head count. The blocks
  // are the flash kernel's, not Sage's own choice: the scale arrays are
  // one entry per its tiles. Banded: one band's queries against the
  // whole sequence's keys (and V), lent nothing -- those outlive every
  // band of a layer.
  const int band = forward_band(seq, n_text);
  // Under Spark the prologue runs inside its call over the whole
  // segment's (regrouped) queries, banded forward or not.
  const bool spark = _spark && _cfg.spark.dense_layers < _cfg.n_layers;
  const bool runs = video_map && _sol && _cfg.sol.dense_layers < _cfg.n_layers;
  return MetalSageAttention::private_bytes(
      _cfg.n_heads, _cfg.n_heads, band > 0 && !spark && !runs ? band : seq,
      seq,
      _cfg.head_dim, MetalSageAttention::nax_query_block(),
      MetalSageAttention::nax_key_block(),
      band > 0 ? 0 : sage_lend_bytes_(seq), 0,
      _sage->pv8_for(_cfg.sage));
}

std::size_t
MetalMiniMaxH3Transformer::i8_scratch_bytes(int seq, int n_text) const
{
  if (!_i8 || seq <= 0) { return 0; }
  // fc2's K is the widest activation, fc1 [2 ffn, hidden] the widest
  // weight; the row bands gemm_ cuts are at most the sequence -- or, in
  // the banded forward, one band.
  const int band = forward_band(seq, n_text);
  return I8GemmContext::forward_bytes_bound(
      band > 0 ? band : seq, _cfg.ffn, 2 * _cfg.ffn, _cfg.hidden,
      _i8->tier() == I8GemmContext::Tier::kAccurate);
}

namespace {

// The A/B for the arena carve. Set VPIPE_H3_NO_VDN_ARENA and the branch
// allocates its own scratch and the readout projection gets its own
// buffer again -- which is the same run costing a gigabyte more, and
// the way to check that the sharing changed nothing but the footprint.
bool
vdn_arena_enabled_()
{
  static const bool on = std::getenv("VPIPE_H3_NO_VDN_ARENA") == nullptr;
  return on;
}

}  // namespace

std::size_t
MetalMiniMaxH3Transformer::vdn_scratch_bytes(const minimax_h3::PackedLayout& L,
                                             int grid_h, int grid_w,
                                             int n_text,
                                             std::size_t* arena_floor,
                                             int radius) const
{
  if (arena_floor != nullptr) { *arena_floor = 0; }
  if (!_vdn || grid_h <= 0 || grid_w <= 0) { return 0; }
  const int tpf = grid_h * grid_w;
  if (L.num_video_rows <= 0 || L.num_video_rows % tpf != 0) { return 0; }
  minimax_h3::MetalVdnBranch::Dims dims;
  dims.heads    = _cfg.n_heads;
  dims.head_dim = _cfg.head_dim;
  dims.hidden   = _cfg.hidden;
  dims.n_layers = _cfg.n_layers;
  dims.matrix_cores = _mc != nullptr && _mc->supports_matrix_cores();
  minimax_h3::MetalVdnBranch::Geometry g;
  g.frames   = L.num_video_rows / tpf;
  g.grid_h   = grid_h;
  g.grid_w   = grid_w;
  g.text_len = n_text;
  // A window that covers the clip turns the linear half off entirely,
  // and then reserve() allocates nothing -- so neither should this.
  // Asked BEFORE ensure_vdn_ has run, though, so the cover has to be
  // recomputed rather than read off _vdn_full_cover.
  const std::vector<minimax_h3::vdn::Bound> bounds =
      minimax_h3::vdn::window_bounds(g.frames, vdn_radius_of(radius),
                                     _vdn_cfg.chunk);
  bool covers = true;
  for (const minimax_h3::vdn::Bound& b : bounds) {
    if (b.lo > 0 || b.hi < g.frames - 1) { covers = false; break; }
  }
  // THE READOUT IS OWED WHETHER OR NOT THE LINEAR HALF RUNS: the gate
  // needs the branch attached, so ensure_vdn_ allocates it under full
  // cover too. [video_rows, inner], bf16 -- 270 MB at 37 frames and
  // 673 at 92, and until now nothing counted it either.
  const std::size_t I = (std::size_t)(_cfg.n_heads * _cfg.head_dim);
  const std::size_t ro = (std::size_t)L.num_video_rows * I * 2;
  if (covers) { return ro; }
  if (!vdn_arena_enabled_()) {
    // The A/B leg: nothing is shared, so the branch's whole scratch is
    // a second allocation again and the projection is its own buffer.
    return ro + (std::size_t)L.num_video_rows * (std::size_t)_cfg.hidden * 2
           + minimax_h3::MetalVdnBranch::scratch_bytes(dims, _vdn_cfg, g);
  }
  if (arena_floor != nullptr) {
    *arena_floor = minimax_h3::MetalVdnBranch::arena_bytes(dims, _vdn_cfg, g);
  }
  return ro + minimax_h3::MetalVdnBranch::pinned_bytes(dims, _vdn_cfg);
}

std::size_t
MetalMiniMaxH3Transformer::video_map_bytes(
    int seq, int video_start, int tpf, const std::vector<std::uint8_t>& map,
    bool matrix_cores, int pins)
{
  if (map.empty() || tpf <= 0) { return 0; }
  int frames = 0;
  while ((std::size_t)(frames + 1) * (std::size_t)(frames + 1) <= map.size())
  {
    ++frames;
  }
  if ((std::size_t)frames * (std::size_t)frames != map.size()) { return 0; }
  const int bq = matrix_cores ? 64 : 32;
  const int bk = matrix_cores ? 32 : 16;
  const minimax_h3::FrameMapSpans sp = minimax_h3::build_frame_map_spans(
      seq, video_start, tpf, frames, map, bq, bk);
  // + the (never read) span bounds the has_spans slot binds.
  return minimax_h3::frame_map_bytes(sp, frames, pins) + 16384;
}

bool
MetalMiniMaxH3Transformer::ensure_video_map_(
    const minimax_h3::PackedLayout& L, int tpf,
    const std::vector<std::uint8_t>& map, int pins, int pin_row, int bq,
    int bk, std::string* err)
{
  const int frames = L.num_video_rows / tpf;
  if (_vm_seq == L.seq_len && _vm_bq == bq && _vm_bk == bk &&
      _vm_vstart == L.video_start && _vm_tpf == tpf && _vm_pins == pins &&
      _vm_pin_row == pin_row && _vm_map == map) {
    return true;
  }
  // The generated frames' part: the block list and the runs are its (a
  // pin's rows and keys lie outside the video, which every block list
  // visits both ways; the kernel's element test reads the whole table).
  std::vector<std::uint8_t> video;
  if (pins > 0) {
    video = minimax_h3::video_part(map, frames, pins);
  }
  const std::vector<std::uint8_t>& vt = pins > 0 ? video : map;
  const minimax_h3::FrameMapSpans bs = minimax_h3::build_frame_map_spans(
      L.seq_len, L.video_start, tpf, frames, vt, bq, bk);
  auto ib = [&](const void* p, std::size_t n) {
    metal_compute::SharedBuffer b =
        _mc->make_shared_buffer(std::max<std::size_t>(n, 16));
    if (!b.empty() && n > 0) { std::memcpy(b.contents(), p, n); }
    return b;
  };
  _vm_qb_off    = ib(bs.off.data(), bs.off.size() * sizeof(int));
  _vm_qb_blocks = ib(bs.blocks.data(), bs.blocks.size() * sizeof(int));
  _vm_table     = ib(map.data(), map.size());
  if (_vm_sp_bounds.empty()) {
    _vm_sp_bounds = _mc->make_shared_buffer(16);
  }
  if (_vm_qb_off.empty() || _vm_qb_blocks.empty() || _vm_table.empty() ||
      _vm_sp_bounds.empty()) {
    if (err != nullptr) {
      *err = "cannot allocate the video attention map's block list";
    }
    return false;
  }
  _vm_map = map;
  _vm_video = vt;
  _vm_frames = frames;
  _vm_pins = pins;
  _vm_pin_row = pin_row;
  _vm_runs.clear();
  _vm_off = bs.off;
  _vm_seq = L.seq_len; _vm_bq = bq; _vm_bk = bk;
  _vm_vstart = L.video_start; _vm_tpf = tpf;
  _vm_kb_sparse = bs.blocks.size();
  _vm_kb_dense = (bs.off.size() - 1) * (std::size_t)((L.seq_len + bk - 1) /
                                                     bk);
  if (_mc->session() != nullptr) {
    std::size_t on = 0;
    for (std::uint8_t v : vt) { on += v != 0; }
    _mc->session()->log_normal(fmt(
        "[h3-dit] video attention map: {} latent frames x {} tokens, {:.1f}% "
        "of video frame pairs attended, {:.1f}% of key blocks visited{}",
        frames, tpf,
        100.0 * (double)on / (double)std::max<std::size_t>(1, vt.size()),
        _vm_kb_dense > 0 ? 100.0 * (double)_vm_kb_sparse /
                               (double)_vm_kb_dense
                         : 100.0,
        pins > 0 ? fmt("; {} pinned picture{} following {} chunk{}", pins,
                       pins == 1 ? "" : "s", pins == 1 ? "its" : "their",
                       pins == 1 ? "" : "s")()
                 : std::string()));
  }
  return true;
}

namespace {

// The map's runs as sparse calls: a run's query rows, its gathered key
// count (the rows outside the video, then the frames it attends) and how
// many of those keys are rows outside the video (`glob`, Sol's sink and
// Spark's exact keys). PINS THAT FOLLOW THEIR CHUNK (`ext`, the kernels'
// table with `pins` columns past the `frames` video ones): a run gathers
// the pins its row allows and leaves the others out of the rows outside
// the video; `pin` says which, in order.
struct VmCall {
  int q0, nr, kn, glob;
  std::vector<int> pin;
};

std::vector<VmCall>
vm_calls(const std::vector<minimax_h3::MapRun>& runs, int seq,
         int video_start, int tpf,
         const std::vector<std::uint8_t>* ext = nullptr, int pins = 0)
{
  std::vector<VmCall> v;
  const int frames = runs.empty() ? 0 : runs.back().f1;
  const int outside = seq - frames * tpf;
  const std::size_t fa = (std::size_t)frames + (std::size_t)pins;
  for (const minimax_h3::MapRun& r : runs) {
    VmCall c{video_start + r.f0 * tpf, (r.f1 - r.f0) * tpf, 0, outside, {}};
    if (ext != nullptr && pins > 0) {
      for (int p = 0; p < pins; ++p) {
        if ((*ext)[(std::size_t)r.f0 * fa + (std::size_t)(frames + p)]) {
          c.pin.push_back(p);
        }
      }
      c.glob = outside - (pins - (int)c.pin.size()) * tpf;
    }
    c.kn = c.glob + r.key_frames * tpf;
    v.push_back(std::move(c));
  }
  return v;
}

std::size_t
vm_page(std::size_t b)
{
  return (std::max<std::size_t>(b, 16) + 16383) / 16384 * 16384;
}

}  // namespace

std::size_t
MetalMiniMaxH3Transformer::video_map_sparse_bytes(
    const Config& c, int seq, int video_start, int tpf,
    const std::vector<std::uint8_t>& map, bool spark, bool matrix_cores,
    std::size_t qkv_lend)
{
  if (map.empty() || tpf <= 0) { return 0; }
  int frames = 0;
  while ((std::size_t)(frames + 1) * (std::size_t)(frames + 1) <= map.size())
  {
    ++frames;
  }
  if ((std::size_t)frames * (std::size_t)frames != map.size()) { return 0; }
  const std::vector<VmCall> calls = vm_calls(
      minimax_h3::map_runs(frames, map), seq, video_start, tpf);
  const std::size_t H = (std::size_t)c.n_heads, D = (std::size_t)c.head_dim;
  int nr = 0, kn = 0;
  for (const VmCall& v : calls) {
    nr = std::max(nr, v.nr);
    kn = std::max(kn, v.kn);
  }
  // The gathered queries and output, keys and values; and the global
  // rows' parameters.
  std::size_t b = 2 * vm_page(H * (std::size_t)nr * D * 2) +
                  2 * vm_page(H * (std::size_t)kn * D * 2) + vm_page(0);
  if (spark) {
    std::vector<std::pair<MetalSparkAttention::Side,
                          MetalSparkAttention::Side>> sides;
    for (const VmCall& v : calls) {
      sides.push_back({{v.nr, 0, v.nr}, {v.kn, video_start,
                                         v.kn - video_start}});
    }
    b += MetalSparkAttention::rect_scratch_max(c.n_heads, sides, c.head_dim,
                                               matrix_cores);
    return b;
  }
  // Sol: the shared arena at the largest remainder past the lend, what
  // each object still keeps of its own past both, and its pinned bytes.
  std::size_t arena = 0;
  for (const VmCall& v : calls) {
    arena = std::max(arena, MetalSolAttention::band_private_bytes(
                                c.n_heads, c.n_heads, v.nr, v.kn, c.head_dim,
                                c.sol.key_block, matrix_cores, qkv_lend, 0));
  }
  b += arena > 0 ? vm_page(arena) : 0;
  for (const VmCall& v : calls) {
    b += MetalSolAttention::band_private_bytes(
             c.n_heads, c.n_heads, v.nr, v.kn, c.head_dim, c.sol.key_block,
             matrix_cores, qkv_lend, arena > 0 ? vm_page(arena) : 0) +
         MetalSolAttention::pinned_bytes();
  }
  return b;
}

std::size_t
MetalMiniMaxH3Transformer::video_map_sparse_scratch_bytes(
    int seq, int n_text, int video_start, int tpf,
    const std::vector<std::uint8_t>& map) const
{
  const bool sol = _sol && _cfg.sol.dense_layers < _cfg.n_layers;
  const bool spark = _spark && _cfg.spark.dense_layers < _cfg.n_layers &&
                     seq >= _cfg.spark.min_tokens;
  if ((!sol && !spark) || seq <= 0) { return 0; }
  const int band = forward_band(seq, n_text);
  const std::size_t lend = (std::size_t)(band > 0 ? band : seq) * 3 *
                           (std::size_t)_cfg.inner() * 2;
  const bool nax = spark ? _spark->uses_matrix_cores()
                         : _sol->uses_matrix_cores();
  return video_map_sparse_bytes(_cfg, seq, video_start, tpf, map, spark, nax,
                                lend);
}

bool
MetalMiniMaxH3Transformer::ensure_vm_sparse_(const VmSparseArgs& a,
                                             int frames, std::string* err)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = m; }
    return false;
  };
  const int NH = _cfg.n_heads, HD = _cfg.head_dim;
  const std::size_t H = (std::size_t)NH, D = (std::size_t)HD;
  if (_vm_runs.empty() || _vm_runs.back().f1 != frames) {
    _vm_runs = minimax_h3::map_runs(frames, _vm_video);
  }
  const std::vector<VmCall> calls =
      vm_calls(_vm_runs, a.seq, a.video_start, a.tpf, &_vm_map, _vm_pins);
  int nr = 0, kn = 0;
  for (const VmCall& v : calls) {
    nr = std::max(nr, v.nr);
    kn = std::max(kn, v.kn);
    if (a.spark) {
      std::string why;
      if (!MetalSparkAttention::supports_rect(
              {v.nr, 0, v.nr}, {v.kn, v.glob, v.kn - v.glob}, HD, &why)) {
        return fail(fmt("spark_attn under the video attention map: the run "
                        "at row {} ({} queries, {} keys): {}", v.q0, v.nr,
                        v.kn, why)());
      }
    }
  }
  auto grow = [&](metal_compute::SharedBuffer& b, std::size_t bytes) {
    if (b.empty() || b.byte_size() < bytes) {
      b = _mc->make_shared_buffer(bytes);
    }
    return !b.empty();
  };
  if (!grow(_vm_qr, H * (std::size_t)nr * D * 2) ||
      !grow(_vm_or, H * (std::size_t)nr * D * 2) ||
      !grow(_vm_kr, H * (std::size_t)kn * D * 2) ||
      !grow(_vm_vr, H * (std::size_t)kn * D * 2) ||
      !grow(_vm_p_glob, sizeof(float) * 64)) {
    return fail("cannot allocate the video attention map's sparse scratch");
  }
  if (a.spark) {
    for (const VmCall& v : calls) {
      if (!_spark->reserve_rect(NH, {v.nr, 0, v.nr},
                                {v.kn, v.glob, v.kn - v.glob}, HD, err)) {
        return false;
      }
    }
    return true;
  }
  // Sol: an object a run, every one lent the dead projection and the
  // shared arena (sized, as the booking is, for the largest remainder).
  const bool nax = _sol->uses_matrix_cores();
  const std::size_t lend = _s.qkv.byte_size();
  std::size_t arena = 0;
  for (const VmCall& v : calls) {
    arena = std::max(arena, MetalSolAttention::band_private_bytes(
                                NH, NH, v.nr, v.kn, HD, _cfg.sol.key_block,
                                nax, lend, 0));
  }
  if (arena > 0 && !grow(_vm_sol_arena, vm_page(arena))) {
    return fail("cannot allocate the video attention map's Sol arena");
  }
  while (_vm_sols.size() < calls.size()) {
    std::string serr;
    auto so = MetalSolAttention::load(_mc, /*bf16=*/true, &serr);
    if (!so) { return fail("sol_attn under the video attention map: " + serr); }
    _vm_sols.push_back(std::move(so));
  }
  const metal_compute::SharedBuffer none;
  for (auto& so : _vm_sols) {
    so->set_arena(_s.qkv, arena > 0 ? _vm_sol_arena : none);
  }
  return true;
}

bool
MetalMiniMaxH3Transformer::encode_vm_sparse_(ComputeEncoder& enc,
                                             const VmSparseArgs& a,
                                             std::string* err)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = m; }
    return false;
  };
  const int NH = _cfg.n_heads, HD = _cfg.head_dim;
  const int seq = a.seq, vs = a.video_start, tpf = a.tpf;
  const int frames = _vm_tpf > 0 ? _vm_frames : 0;
  if (frames <= 0 || vs + frames * tpf != seq) {
    return fail("the video attention map under Sol / Spark needs the "
                "generated video as the sequence's last rows");
  }
  if (!ensure_vm_sparse_(a, frames, err)) { return false; }
  // 1. The rows outside the video -- every key, as under the map alone --
  //    on the masked kernel, their own query extent so the partial last
  //    block writes nothing past them.
  if (vs > 0) {
    const long long tag = ((long long)vs << 32) ^ ((long long)seq << 2) ^
                          (_vm_pins > 0 ? 2 : 0) ^ (_attn_nax ? 1 : 0);
    if (_attn_vm_glob_tag != tag) {
      metal_compute::FunctionConstants fc;
      fc.set_bool(200, (vs % a.bq) == 0).set_bool(201, (seq % a.bk) == 0)
          .set_bool(300, false).set_bool(301, false).set_bool(302, false)
          .set_bool(303, true).set_bool(312, true)
          .set_bool(313, _vm_pins > 0);
      _fn_attn_vm_glob =
          _attn_nax
              ? _lib_attn_nax.function("attn_steel_nax_h_bd128_bf16", fc)
              : _lib_attn.function("attn_steel_h_bd128_bf16", fc);
      if (!_fn_attn_vm_glob.valid()) {
        return fail("the video attention map's steel pipeline (the rows "
                    "outside the video) did not build");
      }
      struct P {
        int B, H, D, qL, kL, gqa_factor;
        float scale;
        int NQ, NK, NQ_aligned, NK_aligned, qL_rem, kL_rem, qL_off;
        std::int64_t Q_strides[3], K_strides[3], V_strides[3],
            O_strides[3];
      };
      auto* p = static_cast<P*>(_vm_p_glob.contents());
      std::memset(p, 0, sizeof(P));
      p->B = 1; p->H = NH; p->D = HD; p->qL = vs; p->kL = seq;
      p->gqa_factor = 1; p->scale = a.scale;
      p->NQ = (vs + a.bq - 1) / a.bq;
      p->NK = (seq + a.bk - 1) / a.bk;
      p->NQ_aligned = vs / a.bq; p->NK_aligned = seq / a.bk;
      p->qL_rem = vs - p->NQ_aligned * a.bq;
      p->kL_rem = seq - p->NK_aligned * a.bk;
      const std::int64_t hm[3] = {(std::int64_t)NH * seq * HD,
                                  (std::int64_t)seq * HD, HD};
      for (int i = 0; i < 3; ++i) {
        p->Q_strides[i] = p->K_strides[i] = p->V_strides[i] =
            p->O_strides[i] = hm[i];
      }
      _attn_vm_glob_tag = tag;
    }
    struct VmSpan { int vs, tpf, nf, anc, qb_stride; };
    const VmSpan span{vs, tpf, frames, 0, 0};
    enc.set_function(_fn_attn_vm_glob);
    enc.set_buffer(0, *a.q); enc.set_buffer(1, *a.k);
    enc.set_buffer(2, *a.v); enc.set_buffer(3, *a.out);
    enc.set_buffer(4, _vm_p_glob);
    enc.set_buffer(8, _vm_qb_off);
    enc.set_buffer(9, _vm_qb_blocks);
    enc.set_constant(10, span);
    enc.set_buffer(11, _vm_sp_bounds);
    enc.set_buffer(23, _vm_table);
    enc.set_constant(24, 0);
    const int pins[2] = {_vm_pin_row, _vm_pins};
    enc.set_constant(25, pins);
    enc.dispatch({32u * (unsigned)((vs + a.bq - 1) / a.bq),
                  4u * (unsigned)NH, 1}, {32, 4, 1});
    _flops.attention(NH, (long long)vs * seq, HD);
  }
  // 2. Each run: its queries, and the keys it may read, gathered; one
  //    rectangular sparse call; its output back to its rows.
  const std::vector<VmCall> calls =
      vm_calls(_vm_runs, seq, vs, tpf, &_vm_map, _vm_pins);
  // The rows outside the video a run gathers, as [first, count) runs of
  // the sequence: all of them, or -- pins following their chunk -- those
  // before the pins, the run's own pins, those after.
  auto outside_runs = [&](const VmCall& v) {
    std::vector<std::pair<int, int>> o;
    if (_vm_pins <= 0) {
      o.push_back({0, vs});
      return o;
    }
    const int ps = _vm_pin_row, pe = _vm_pin_row + _vm_pins * tpf;
    if (ps > 0) { o.push_back({0, ps}); }
    for (int p : v.pin) { o.push_back({ps + p * tpf, tpf}); }
    if (pe < vs) { o.push_back({pe, vs - pe}); }
    return o;
  };
  for (std::size_t i = 0; i < calls.size(); ++i) {
    const VmCall& v = calls[i];
    const minimax_h3::MapRun& r = _vm_runs[i];
    _head_rows.encode(enc, *a.q, 0, seq, v.q0, _vm_qr, 0, v.nr, 0, NH, HD,
                      v.nr);
    const std::vector<std::pair<int, int>> outside = outside_runs(v);
    for (int side = 0; side < 2; ++side) {
      const metal_compute::SharedBuffer& src = side == 0 ? *a.k : *a.v;
      const metal_compute::SharedBuffer& dst = side == 0 ? _vm_kr : _vm_vr;
      int at = 0;
      for (const auto& g : outside) {
        _head_rows.encode(enc, src, 0, seq, g.first, dst, 0, v.kn, at, NH,
                          HD, g.second);
        at += g.second;
      }
      for (const auto& kr : r.keys) {
        const int n = (kr.second - kr.first) * tpf;
        _head_rows.encode(enc, src, 0, seq, vs + kr.first * tpf, dst, 0,
                          v.kn, at, NH, HD, n);
        at += n;
      }
    }
    std::string serr;
    if (a.spark) {
      _spark->set_sage(a.sage, a.sage_cfg);
      if (!_spark->encode_rect(enc, _vm_qr, _vm_kr, _vm_vr, _vm_or, NH, HD,
                               {v.nr, 0, v.nr}, {v.kn, v.glob, v.kn - v.glob},
                               a.scale, _spark_fwd, &serr)) {
        return fail("spark_attn under the video attention map: " + serr);
      }
      spark_count_rect_(NH, v.nr, v.kn, v.kn - v.glob, HD);
    } else {
      MetalSolAttention* so = _vm_sols[i].get();
      bool sage_ok = false;
      if (a.sage != nullptr && so->uses_matrix_cores()) {
        const MetalSageAttention::Operand qo{&_vm_qr, 0, HD, v.nr * HD};
        const MetalSageAttention::Operand ko{&_vm_kr, 0, HD, v.kn * HD};
        const MetalSageAttention::Operand vo{&_vm_vr, 0, HD, v.kn * HD};
        std::string gerr;
        sage_ok = a.sage->prepare(enc, qo, ko, NH, NH, v.nr, v.kn, HD,
                                  so->query_block(), so->key_block_unit(),
                                  MetalSolAttention::compose(a.sage_cfg),
                                  &gerr, &vo);
        if (!sage_ok) { return fail("sage_attn: " + gerr); }
      }
      so->set_sage(sage_ok ? a.sage : nullptr);
      sol::Config sc = _sol_fwd;
      sc.sink_start = 0;
      sc.sink_tokens = v.glob;
      MetalSolAttention::Band bd;
      bd.q_tokens = v.nr;
      bd.k_tokens = v.kn;
      bd.q_rows = v.nr;
      bd.k_rows = v.kn;
      // Where the run's queries sit among the gathered keys: the local
      // band is measured there (a far key frame gathered beside them
      // reads as near -- the band is the run's neighbourhood in what it
      // may attend, not in the clip).
      bd.q_off = v.glob + r.before * tpf;
      bd.q_row0 = 0;
      if (!so->encode(enc, _vm_qr, _vm_kr, _vm_vr, _vm_or, NH, NH, bd, HD,
                      a.scale, sc, &serr)) {
        return fail("sol_attn under the video attention map: " + serr);
      }
      _flops.add(_sol_flops.routed(
          attention_flops(NH, (long long)v.nr * v.kn, HD),
          so->total_blocks()));
      _sol_routed_total += so->total_blocks();
    }
    _head_rows.encode(enc, _vm_or, 0, v.nr, 0, *a.out, 0, seq, v.q0, NH, HD,
                      v.nr);
  }
  return true;
}

void
MetalMiniMaxH3Transformer::spark_count_rect_(int heads, int nq, int kn,
                                             int nk, int hd)
{
  const long long nbq = nq / spark::kBlock, nbk = nk / spark::kBlock;
  const long long P = nbq * spark::kBlock, Pk = nbk * spark::kBlock;
  const long long kk = spark::topk_count(_spark_fwd.topk_ratio, (int)nbk);
  const long long pairs =
      P * (kk * spark::kBlock + ((long long)kn - Pk) + nbk) +
      ((long long)nq - P) * kn;
  _flops.attention(heads, pairs, hd);
  _spark_exact += (long long)heads * nbq * kk;
  _spark_total += (long long)heads * nbq * nbk;
}

long long
MetalMiniMaxH3Transformer::sol_kept_now_() const
{
  long long got = 0;
  for (const MetalSolAttention* o : {_sol.get(), _sol_tail.get()}) {
    if (o != nullptr) { got += o->exact_blocks(); }
  }
  for (const auto& o : _vm_sols) { got += o->exact_blocks(); }
  return got;
}

bool
MetalMiniMaxH3Transformer::ensure_vdn_(const Step& in,
                                       const minimax_h3::PackedLayout& L,
                                       int bq, int bk, std::string* err)
{
  auto fail = [&](const std::string& what) {
    if (err != nullptr) { *err = what; }
    return false;
  };
  const int tpf = in.video_grid_h * in.video_grid_w;
  if (tpf <= 0 || L.num_video_rows % tpf != 0) {
    return fail("the video grid does not divide the video rows");
  }
  const int frames = L.num_video_rows / tpf;
  // This forward's reach: its step's own, else the request's.
  const int radius = vdn_radius_of(in);

  // THE WINDOW FIRST, because whether the linear half runs at all
  // decides whether its buffers are worth allocating -- and at
  // production geometry they are gigabytes.
  if (_vdn_frames != frames || _vdn_tpf != tpf
      || _vdn_vstart != L.video_start || _vdn_seq != L.seq_len
      || _vdn_built_radius != radius) {
    minimax_h3::vdn::WindowMask mask;
    mask.seq_len          = L.seq_len;
    mask.video_start      = L.video_start;
    mask.num_frames       = frames;
    mask.tokens_per_frame = tpf;
    mask.anchors          = _vdn_cfg.anchors;
    mask.bounds = minimax_h3::vdn::window_bounds(frames, radius,
                                                 _vdn_cfg.chunk);
    const minimax_h3::vdn::WindowSpans sp =
        minimax_h3::vdn::build_window_spans(mask);
    auto ib = [&](const std::vector<int>& v) {
      metal_compute::SharedBuffer b =
          _mc->make_shared_buffer(v.size() * sizeof(int));
      if (!b.empty()) {
        std::memcpy(b.contents(), v.data(), v.size() * sizeof(int));
      }
      return b;
    };
    _vdn_span_off = ib(sp.off);
    _vdn_span_lo  = ib(sp.start);
    _vdn_span_hi  = ib(sp.end);
    if (_vdn_span_off.empty() || _vdn_span_lo.empty()
        || _vdn_span_hi.empty()) {
      return fail("cannot allocate the VDN window spans");
    }
    _vdn_bounds = mask.bounds;
    // The reference's own predicate, and it must stay that predicate:
    // the two halves partition the keys, so anything that makes them
    // disagree about the window's edge double counts or drops frames.
    _vdn_full_cover = true;
    for (const minimax_h3::vdn::Bound& b : mask.bounds) {
      if (b.lo > 0 || b.hi < frames - 1) { _vdn_full_cover = false; break; }
    }
    _vdn_frames = frames;
    _vdn_tpf    = tpf;
    _vdn_vstart = L.video_start;
    _vdn_seq    = L.seq_len;
    _vdn_built_radius = radius;
    // The block list and the kernel's bounds below are this window's
    // too: a radius changed at the same geometry leaves their tag as it
    // was, and they would walk the old window.
    _vdn_bspan_seq = -1;
  }
  if (_vdn_full_cover) { return true; }

  // The block-sparse form of the same window, for whichever steel kernel
  // the caller resolved: 32x16 for the ALU one, 64x32 for the matrix-core
  // one. Both carry the has_spans specialisation, so the tiles are the
  // caller's to choose -- but a list built for one grid read against the
  // other is a different window and not a slower answer, which is why
  // the tag below carries them.
  if (bq <= 0 || bk <= 0) { return fail("no block tiling for the window"); }
  if (_vdn_bspan_seq != L.seq_len || _vdn_bspan_bq != bq
      || _vdn_bspan_bk != bk) {
    minimax_h3::vdn::WindowMask bm;
    bm.seq_len          = L.seq_len;
    bm.video_start      = L.video_start;
    bm.num_frames       = frames;
    bm.tokens_per_frame = tpf;
    bm.anchors          = _vdn_cfg.anchors;
    bm.bounds           = _vdn_bounds;
    const minimax_h3::vdn::BlockSpans bs =
        minimax_h3::vdn::build_block_spans(bm, bq, bk);
    auto ib = [&](const std::vector<int>& v) {
      metal_compute::SharedBuffer b =
          _mc->make_shared_buffer(v.size() * sizeof(int));
      if (!b.empty()) {
        std::memcpy(b.contents(), v.data(), v.size() * sizeof(int));
      }
      return b;
    };
    _vdn_qb_off    = ib(bs.off);
    _vdn_qb_blocks = ib(bs.blocks);
    // Five ints now: AttnSpanParams gained qb_stride.
    _vdn_sp_params = _mc->make_shared_buffer(5 * sizeof(int));
    _vdn_sp_bounds =
        _mc->make_shared_buffer((std::size_t)frames * 2 * sizeof(int));
    if (_vdn_qb_off.empty() || _vdn_qb_blocks.empty()
        || _vdn_sp_params.empty() || _vdn_sp_bounds.empty()) {
      return fail("cannot allocate the VDN block spans");
    }
    int* sp = static_cast<int*>(_vdn_sp_params.contents());
    sp[0] = L.video_start;
    sp[1] = tpf;
    sp[2] = frames;
    // Bit 0 is anchor COLUMNS, bit 1 anchor ROWS -- the kernel's
    // spelling of AnchorFrames, which it cannot see.
    sp[3] = (_vdn_cfg.anchors == minimax_h3::vdn::AnchorFrames::kColumns
             || _vdn_cfg.anchors == minimax_h3::vdn::AnchorFrames::kBoth)
                ? 1
                : 0;
    sp[3] |= (_vdn_cfg.anchors == minimax_h3::vdn::AnchorFrames::kRows
              || _vdn_cfg.anchors == minimax_h3::vdn::AnchorFrames::kBoth)
                 ? 2
                 : 0;
    // qb_stride 0: VDN's window is geometric, so every head walks the
    // SAME block list. Sol-Attn is the caller that sets this.
    sp[4] = 0;
    int* bnd = static_cast<int*>(_vdn_sp_bounds.contents());
    for (int f = 0; f < frames; ++f) {
      bnd[2 * f]     = _vdn_bounds[(std::size_t)f].lo;
      bnd[2 * f + 1] = _vdn_bounds[(std::size_t)f].hi;
    }
    _vdn_bspan_seq = L.seq_len;
    _vdn_bspan_bq  = bq;
    _vdn_bspan_bk  = bk;
    _vdn_kb_sparse = bs.blocks.size();
    _vdn_kb_dense = bs.off.size() > 1
                        ? (bs.off.size() - 1)
                              * (std::size_t)((L.seq_len + bk - 1) / bk)
                        : 0;
    // INFO and not debug: this is the line that says whether the hybrid
    // is doing anything at all at this geometry. Full cover turns the
    // linear half off and makes the run the stock model plus a gate --
    // correct, and indistinguishable from the outside -- so without a
    // report a short clip looks like a VDN generation and is not one.
    // Once per geometry, not per forward.
    // A KEYFRAME ANCHOR IS OUTSIDE THE WINDOW, and that is the layout
    // upstream runs it in. The branch was trained text-to-video, and
    // OpenVDN has since published first-frame, last-frame and
    // first-and-last conditioning on the SAME checkpoints (2026-09-08):
    // the keyframes are packed ahead of the generated video, held at
    // t = 0.999, and treated like the prompt and the soundtrack --
    // dense both ways in the window softmax and absent from the linear
    // scan. That is what falls out here too: the conditioning rows sit
    // below video_start, so the mask keeps them GLOBAL, and the branch,
    // sized from num_video_rows, never sees them. So it is reported,
    // not warned about.
    //
    // A REFERENCE is the same GEOMETRY and a different claim. Upstream's
    // "Ref2VA-like" mode (2026-09-17) packs references through the FL2VA
    // weights and renders with them, so on this partition the pairing is
    // published and reported. On the Ref2VA partition the branch would
    // be attached to blocks it was not trained with, which nothing
    // published does -- that one still warns.
    //
    // Which of the two this is comes off the LAYOUT, not off the
    // partition, and that distinction is the whole point of the mode:
    // references now run on FL2VA weights, so the partition no longer
    // says what the conditioning rows are. It also keeps the wording
    // honest -- a reference has no frame count, since each one carries
    // its own geometry, so dividing the rows by the target's rows-per-
    // frame would print a number that means nothing.
    if (_mc->session() != nullptr && L.num_condition_rows > 0) {
      if (L.ref2va && _cfg.partition == "ref2va") {
        _mc->session()->warn(fmt(
            "MetalMiniMaxH3Transformer: VDN's branch is trained on the "
            "FL2VA partition's blocks and this is Ref2VA; its {} condition "
            "rows are attended densely, outside the window, and the linear "
            "branch does not see them -- no published configuration pairs "
            "the two", L.num_condition_rows));
      } else if (L.ref2va) {
        _mc->session()->info(fmt(
            "MetalMiniMaxH3Transformer: VDN with {} condition rows "
            "(Ref2VA-like on the FL2VA partition), attended densely "
            "outside the window and skipped by the linear branch, as "
            "upstream conditions on them", L.num_condition_rows));
      } else {
        const int kf = tpf > 0 ? L.num_condition_rows / tpf : 0;
        _mc->session()->info(fmt(
            "MetalMiniMaxH3Transformer: VDN with {} keyframe {} ({} "
            "conditioning rows), attended densely outside the window and "
            "skipped by the linear branch, as upstream conditions on them",
            kf, kf == 1 ? "frame" : "frames", L.num_condition_rows));
      }
    }
    if (_mc->session() != nullptr && _vdn_kb_dense > 0) {
      _mc->session()->info(fmt(
          "MetalMiniMaxH3Transformer: VDN window over {} frames of {} "
          "tokens -- {}, {} of {} key blocks ({:.1f}% of dense)",
          frames, tpf,
          _vdn_full_cover ? "COVERS THE CLIP, so the linear half is off"
                          : "windowed",
          _vdn_kb_sparse, _vdn_kb_dense,
          100.0 * (double)_vdn_kb_sparse / (double)_vdn_kb_dense));
    }
  }

  const int I = _cfg.n_heads * _cfg.head_dim;
  const std::size_t vrows = (std::size_t)L.num_video_rows;
  if (_vdn_ro.byte_size() < vrows * (std::size_t)I * 2) {
    _vdn_ro = _mc->make_shared_buffer(vrows * (std::size_t)I * 2);
    if (_vdn_ro.empty()) { return fail("cannot allocate the VDN readout"); }
    // ZEROED, and it stays that way where it matters. Under anchors
    // `both` the branch never WRITES frames 0 and F-1 -- the softmax
    // side covers them in both directions, so the partition makes their
    // readout exactly zero -- and this buffer is reused across all 50
    // blocks. Left unzeroed those two frames would project whatever the
    // allocator handed over into the residual stream, once per block:
    // not a crash and not a NaN, just two frames of noise.
    std::memset(_vdn_ro.contents(), 0, _vdn_ro.byte_size());
  }
  // THE PROJECTION IS A WINDOW OVER `ob`, not an allocation. It is
  // written by the branch's out projection, which is encoded after the
  // model's own -- and the model's own is the last reader of `ob`. The
  // residual add consumes it on the next dispatch, long before the FF
  // writes over the front of the arena.
  //
  // It fits the window by construction: video rows are a run inside the
  // packed sequence, so vrows <= seq, and hidden < inner. Asserted
  // rather than assumed, because the two shapes come from different
  // places and a config where they crossed would corrupt the residual
  // stream quietly.
  const std::size_t projb = vrows * (std::size_t)_cfg.hidden * 2;
  const std::size_t win = (std::size_t)_s.seq * (std::size_t)I * 2;
  if (!vdn_arena_enabled_()) {
    if (_vdn_proj.byte_size() < projb) {
      _vdn_proj = _mc->make_shared_buffer(projb);
      if (_vdn_proj.empty()) {
        return fail("cannot allocate the VDN projection");
      }
    }
    return true;
  }
  if (_s.attn.byte_size() < 4 * win + projb) {
    return fail("the attention arena cannot hold the VDN projection");
  }
  _vdn_proj = _s.attn.subview(4 * win, projb);
  // And the branch's own scratch out of the same arena, ahead of that
  // window -- see MetalVdnBranch::set_arena for why nothing in it is
  // live while the branch runs.
  _vdn->set_arena(_s.attn);
  return true;
}


// ---- the ANE tier ---------------------------------------------------

bool
MetalMiniMaxH3Transformer::ane_setup_(int seq, int chunk)
{
  if (_ane_tried) { return _ane != nullptr; }
  _ane_tried = true;
  if (_mc->session() == nullptr || seq <= 0) { return false; }
  // `ane_rows` 0 means auto-balance from the two engines' measured times.
  AneFeedForward::Options o;
  o.session = _mc->session();
  o.mc      = _mc;
  o.tag     = "minimax-h3";
  o.int8    = _cfg.ane_int8;
  o.int8_plain = _cfg.ane_int8_plain;
  o.hidden  = _cfg.hidden;
  o.ffn     = _cfg.ffn;
  o.seq     = seq;
  o.rows    = _cfg.ane_rows;
  o.chunk   = chunk;
  o.profile = std::getenv("VPIPE_H3_ANE_PROFILE") != nullptr;
  _ane = AneFeedForward::create(o);
  return _ane != nullptr;
}

bool
MetalMiniMaxH3Transformer::ane_stageable_(const Linear& l)
{
  // The module has no bias: a projection carrying one keeps the GPU.
  if (l.empty() || !l.b.empty()) { return false; }
  // NVFP4 has no staging of its own yet: such a projection keeps the GPU
  // (where it widens per GEMM), the others in the block go on.
  if (l.f8 == fp8::Format::kNVFP4) { return false; }
  // ComfyUI's int8 (ConvRot or not) and W4A8: staged as the bf16 values
  // the GPU's widening holds (AneFfnSource::kInt8 / kW4A8). Per-row or
  // per-tensor f32 scales; a rotation a power of four dividing the row.
  if (l.f8 == fp8::Format::kI8 || l.f8 == fp8::Format::kW4A8) {
    if (l.f8_scale.empty() ||
        (l.f8_rot != 0 && !fp8::convrot_group_ok(l.f8_rot))) {
      return false;
    }
    return l.f8 == fp8::Format::kI8 ||
           (l.f8_qgroup > 0 && !l.f8_srel.empty());
  }
  // Dense bf16, FP8, or 4/8-bit affine with all three parts.
  if (!l.quantized) { return true; }
  return (l.bits == 4 || l.bits == 8) && !l.scales.empty() &&
         !l.qbias.empty();
}

AneFfnSource
MetalMiniMaxH3Transformer::ane_source_(const Linear& l)
{
  AneFfnSource s;
  s.w         = &l.w;
  s.codes     = &l.codes;
  s.scales    = &l.scales;
  s.qbias     = &l.qbias;
  s.quantized = l.quantized;
  s.bits      = l.bits;
  if (l.f8 == fp8::Format::kI8 || l.f8 == fp8::Format::kW4A8) {
    // The codes (one a byte, or two nibbles a byte), the f32 row scale,
    // the rotation; W4A8's relative scales and codebook beside them.
    s.w      = &l.codes;
    s.bits   = l.f8 == fp8::Format::kI8 ? AneFfnSource::kInt8
                                        : AneFfnSource::kW4A8;
    s.scales = &l.f8_scale;
    s.rot    = l.f8_rot;
    if (l.f8 == fp8::Format::kW4A8) {
      s.srel     = &l.f8_srel;
      s.codebook = l.f8_cb.empty() ? nullptr : &l.f8_cb;
      s.qgroup   = l.f8_qgroup;
    }
  } else if (l.is_fp8()) {
    // FP8: the codes, one per element, and the f32 scale in `scales`,
    // which a dense source has no other use for (shared/ane-ffn.h).
    s.w      = &l.codes;
    s.bits   = l.f8 == fp8::Format::kE5M2 ? AneFfnSource::kFp8E5M2
                                          : AneFfnSource::kFp8E4M3;
    s.scales = l.f8_scale.empty() ? nullptr : &l.f8_scale;
  }
  return s;
}

bool
MetalMiniMaxH3Transformer::ane_eligible_(int L, const Block& b, bool adapted)
{
  if (_ane == nullptr) { return false; }
  // A low-rank projection (Config::flash) has no weight to build from.
  if (b.fc1.lr != nullptr || b.fc2.lr != nullptr) { return false; }
  const int cap = (_cfg.ane_layers > 0)
                      ? std::min(_cfg.ane_layers, _cfg.n_layers)
                      : _cfg.n_layers;
  if (L >= cap) { return false; }
  // An adapter is merged into the staged rows, which needs its rows in
  // fc1's own order -- true of the [gate; up] halves, not of the
  // interleaved pairs.
  const bool ok = !(adapted && b.fc1.gu_inter) && ane_stageable_(b.fc1) &&
                  ane_stageable_(b.fc2);
  if (!ok && !_ane_skip_warned && _mc->session() != nullptr) {
    _ane_skip_warned = true;
    _mc->session()->warn(fmt(
        "minimax-h3: block {} {}, so it (and any like it) keeps the GPU "
        "feed-forward", L,
        adapted && b.fc1.gu_inter
            ? "has an adapter on an interleaved fc1"
            : "has no bias-free feed-forward the ANE can stage (bf16, "
              "FP8, int8, W4A8 or 4/8-bit affine)"));
  }
  return ok;
}

void
MetalMiniMaxH3Transformer::ane_stage_(int L, const Block& b,
                                      const LoraStack& fc1,
                                      const LoraStack& fc2)
{
  auto view = [](const Linear& l, std::size_t stride, std::size_t offset,
                 const LoraStack& st) {
    AneFfnSource s = ane_source_(l);
    s.stride    = stride;
    s.offset    = offset;
    // B is [out rows, rank] in the weight's own row order, so the source
    // row that indexes the weight indexes B too.
    for (int i = 0; i < st.n && s.deltas < AneFfnSource::kMaxDeltas; ++i) {
      AneFfnSource::Delta& d = s.delta[s.deltas++];
      d.a     = &st.s[i].f->a;
      d.b     = &st.s[i].f->b;
      d.rank  = st.s[i].f->b_rank();
      d.group = st.s[i].f->group;
      d.parts = st.s[i].f->parts;
      d.scale = st.s[i].scale;
      d.b_stride = stride;        // the fc1 adapter is laid out like fc1
      d.b_offset = offset;
    }
    return s;
  };
  // fc1 is [gate; up], GATE first -- two halves as loaded, or (g, u) pairs
  // once interleaved for the fused kernel.
  const std::size_t FF = (std::size_t)_cfg.ffn;
  const bool inter = b.fc1.gu_inter;
  _ane->stage(L, inter ? view(b.fc1, 2, 0, fc1) : view(b.fc1, 1, 0, fc1),
              inter ? view(b.fc1, 2, 1, fc1) : view(b.fc1, 1, FF, fc1),
              view(b.fc2, 1, 0, fc2), _quant_group);
}

bool
MetalMiniMaxH3Transformer::ane_qkv_setup_(int seq, int chunk)
{
  if (_ane_qkv_tried) { return _ane_qkv != nullptr; }
  _ane_qkv_tried = true;
  if (_mc->session() == nullptr || seq <= 0) { return false; }
  AneFeedForward::Options o;
  o.session = _mc->session();
  o.mc      = _mc;
  o.tag     = "minimax-h3-qkv";
  o.int8    = _cfg.ane_int8;
  o.int8_plain = _cfg.ane_int8_plain;
  o.hidden  = _cfg.hidden;
  o.ffn     = 3 * _cfg.inner();          // output width
  o.seq     = seq;
  o.chunk   = chunk;
  o.matmul  = true;
  o.profile = std::getenv("VPIPE_H3_ANE_PROFILE") != nullptr;
  if (const char* r = std::getenv("VPIPE_H3_ANE_QKV_ROWS")) {
    o.rows = (float)std::atof(r);
  }
  _ane_qkv = AneFeedForward::create(o);
  return _ane_qkv != nullptr;
}

bool
MetalMiniMaxH3Transformer::ane_qkv_eligible_(int L, const Block& b)
{
  if (_ane_qkv == nullptr) { return false; }
  if (b.qkv.lr != nullptr) { return false; }
  const int cap = (_cfg.ane_layers > 0)
                      ? std::min(_cfg.ane_layers, _cfg.n_layers)
                      : _cfg.n_layers;
  if (L >= cap) { return false; }
  return ane_stageable_(b.qkv);
}

void
MetalMiniMaxH3Transformer::ane_qkv_stage_(int L, const Block& b,
                                          const LoraStack& lora)
{
  AneFfnSource s = ane_source_(b.qkv);
  // The qkv adapter's B rows were permuted to the projection's own head
  // grouping at bind, so they map 1:1 (the Delta defaults).
  for (int i = 0; i < lora.n && s.deltas < AneFfnSource::kMaxDeltas; ++i) {
    AneFfnSource::Delta& d = s.delta[s.deltas++];
    d.a     = &lora.s[i].f->a;
    d.b     = &lora.s[i].f->b;
    // A banded q/k/v pair merges part by part (see Delta::group).
    d.rank  = lora.s[i].f->b_rank();
    d.group = lora.s[i].f->group;
    d.parts = lora.s[i].f->parts;
    d.scale = lora.s[i].scale;
  }
  _ane_qkv->stage(L, s, _quant_group);
}

std::size_t
MetalMiniMaxH3Transformer::ane_runtime_bytes(const Config& c,
                                             int seq) noexcept
{
  // A rank's modules are its share's widths (as rank_config narrows
  // them; a Config it already narrowed reads the same). At the
  // configured chunk: a banded rank's is never larger (ane_chunk_for_).
  const bool rank = c.tp.active();
  const int ffn = rank ? c.tp.ffn() : c.ffn;
  const int inner = (rank ? c.tp.heads() : c.n_heads) * c.head_dim;
  std::size_t n =
      AneFeedForward::runtime_bytes(c.hidden, ffn, seq, ane_chunk_rows());
  // The fused qkv projection's module, when the graph asked for it. The
  // preflight in generate-video booked this term long before the CLAIM
  // did, so the gate and the plan disagreed about the same tier; they
  // read the same function now.
  if (c.ane_qkv || std::getenv("VPIPE_H3_ANE_QKV") != nullptr) {
    n += AneFeedForward::matmul_runtime_bytes(c.hidden, 3 * inner, seq,
                                              ane_chunk_rows());
  }
  return n;
}

std::size_t
MetalMiniMaxH3Transformer::ane_held_bytes() const noexcept
{
  std::size_t n = 0;
  if (_ane != nullptr) {
    n += AneFeedForward::runtime_bytes(_cfg.hidden, _cfg.ffn, 0,
                                       _ane->chunk());
  }
  if (_ane_qkv != nullptr) {
    n += AneFeedForward::matmul_runtime_bytes(_cfg.hidden, 3 * _cfg.inner(),
                                              0, _ane_qkv->chunk());
  }
  return n;
}

int
MetalMiniMaxH3Transformer::ane_chunk_rows() noexcept
{
  return AneFeedForward::chunk_rows("VPIPE_H3_ANE_CHUNK");
}

int
MetalMiniMaxH3Transformer::ane_chunk_for_(int band) noexcept
{
  // A whole block's rows, or a chunk pinned by hand: as configured.
  if (band <= 0 || std::getenv("VPIPE_H3_ANE_CHUNK") != nullptr) {
    return ane_chunk_rows();
  }
  // A BAND's: the ANE runs whole chunks of its share (planned_rows), and
  // a 2048-row chunk would leave it none of a 1,152-row band at half. So
  // the largest of 2048 / 1024 / 512 / 256 that a quarter of the band
  // holds -- its opening half two chunks -- the balancer moving whole
  // chunks from there.
  int chunk = ane_chunk_rows();
  while (chunk > 256 && chunk > band / 4) { chunk /= 2; }
  return chunk;
}

MetalMiniMaxH3Transformer::Velocity
MetalMiniMaxH3Transformer::forward(const Step& in, std::string* err)
{
  auto fail = [&](std::string m) -> Velocity {
    if (err != nullptr) { *err = std::move(m); }
    return {};
  };
  const Config& c = _cfg;
  // A failure latched by a forward that returned early is not this one's.
  _lr_failed = false;
  // Sage's int8 P*V for THIS forward: configured, its kernels on this
  // host (pv8_for), and not one of the early steps the loop keeps on the
  // int8 QK alone. `sage8` is the config the prologues are handed,
  // saying so.
  const bool pv8_on =
      _sage && _sage->pv8_for(c.sage) && !in.sage_pv8_off && !in.sage_off;
  sage::Config sage8 = c.sage;
  sage8.pv8 = pv8_on;
  if (in.layout == nullptr || in.timesteps == nullptr ||
      in.row_timestep_index == nullptr || in.text == nullptr) {
    return fail("incomplete Step");
  }
  // A RANK exchanges through its generation's channel; with none open a
  // forward would compute this rank's share alone.
  if (c.tp.active() && _tp_pipe == nullptr) {
    return fail("tensor parallel: no generation is open on this rank "
                "(begin_tp_generation)");
  }
  // ...and one that failed -- an exchange, a forward that did not reach
  // its end -- is refused before anything is encoded: its waits are
  // released, so it would run its whole GPU work on wrong sums.
  if (c.tp.active() && _tp_pipe->failed()) {
    return fail("tensor parallel: " + _tp_pipe->error());
  }
  const h3::PackedLayout& L = *in.layout;
  const int seq = L.seq_len;
  const int n_t = (int)in.timesteps->size();
  const int n_video = (int)L.video_indices.size();
  // TOTAL audio rows, reference and generated. `num_audio_rows` counts
  // the GENERATED ones alone, which is all a `t2va` / `fl2va` layout
  // has -- a `ref2va` request also carries a reference block per
  // audio-bearing reference, and every one of them is a row the caller
  // hands in and the head writes back.
  const int n_audio = (int)L.audio_indices.size();
  const int n_text = L.num_text_rows;
  const int n_cond = L.num_condition_rows;
  const int H = c.hidden, I = c.inner(), NH = c.n_heads, HD = c.head_dim;
  const int FF = c.ffn, VPE = c.video_patch_elems(), AC = c.audio_channels;
  // How the fused [rows, 3*I] qkv projection groups its output. Two
  // layouts ship, with the SAME name and the SAME shape, so nothing in
  // the checkpoint distinguishes them -- `qkv_per_head` records where
  // the weights came from (see the Config comment).
  //
  //   per head (MiniMaxAI's release):  [h0(q,k,v) | h1(q,k,v) | ...]
  //     a head is 3*HD apart, q/k/v are HD apart WITHIN it
  //   flat (Comfy-Org's conversion):   [all q | all k | all v]
  //     a head is HD apart, q/k/v are I apart
  // MUST agree with qkv_fused_row(), which places a split adapter's
  // rows into this same layout; the two are pinned together by a test.
  const int QKV_HSTRIDE = c.qkv_per_head ? 3 * HD : HD;
  const int Q_OFF = 0;
  const int K_OFF = c.qkv_per_head ? HD : I;
  const int V_OFF = c.qkv_per_head ? 2 * HD : 2 * I;
  if (seq <= 0 || n_t <= 0 || n_text <= 0) { return fail("empty sequence"); }
  if ((int)in.row_timestep_index->size() != seq) {
    return fail("row_timestep_index does not match the layout");
  }
  if (two_time_active() &&
      (in.endpoints == nullptr ||
       in.endpoints->size() != in.timesteps->size())) {
    // Refused, not defaulted. A flow-map adapter's blocks were trained
    // under the blended embedding; run with emb(t) alone they produce a
    // plausible, wrong velocity -- the one failure nobody would notice.
    if (_flow_builtin) {
      return fail("HyperFlow H3 Flash has no single-time mode: every "
                  "forward needs its timesteps' ENDPOINTS (Step::endpoints, "
                  "from build_row_time_pairs)");
    }
    return fail("a flow-map (HyperFlow) adapter is live, so every forward "
                "needs its timesteps' ENDPOINTS (Step::endpoints, from "
                "build_row_time_pairs); set its lora scale to 0 to run the "
                "base model");
  }
  if (n_audio > 0 && in.audio == nullptr) {
    return fail("the layout has audio rows but no audio latents");
  }
  if (n_audio > 0 && !c.audio) {
    return fail("the layout has audio rows and this DiT has no audio "
                "branch (audio_enabled false)");
  }
  if (in.out_head >= (int)_step_out.size()) {
    return fail(fmt("output head {} asked for, {} loaded (set_step_heads)",
                    in.out_head, _step_out.size())());
  }
  if (in.basis_step >= 0) {
    for (const LoraSlot& sl : _lora) {
      for (const LoraSlot::BasisHead* h :
           {&sl.basis_video, &sl.basis_audio}) {
        if (!h->b.empty() && in.basis_step >= (int)h->step.size()) {
          return fail(fmt("curvature heads for step {} asked for, {} "
                          "folded (set_basis_steps)", in.basis_step,
                          h->step.size())());
        }
      }
    }
    if (const std::string why = basis_base_replaced_(in.out_head);
        !why.empty()) {
      return fail("AnyFlow 2.0 heads: " + why);
    }
  }
  // A plain head LoRA over a per-step head (set_step_heads) is added to
  // a weight it was not trained on -- as any LoRA over a replaced
  // weight. Said once.
  if (in.out_head >= 0 && !_head_lora_over_step_said &&
      _mc->session() != nullptr) {
    for (const LoraSlot& sl : _lora) {
      if (sl.scale != 0.0f && !sl.head_video.empty()) {
        _head_lora_over_step_said = true;
        _mc->session()->info(fmt(
            "MetalMiniMaxH3Transformer: a LoRA on the output head is added "
            "over per-step head {}, which it was not trained on",
            in.out_head));
        break;
      }
    }
  }
  // A layout with NO video rows is legal: TaoMate-H3's audio teacher is a
  // text + audio sequence, and the reference runs it as one.
  if (n_video > 0 && in.video == nullptr) {
    return fail("the layout has video rows but no video latents");
  }
  if (n_audio <= 0 && n_video <= 0) {
    return fail("the layout has neither video nor audio rows");
  }
  if (n_video > 0 &&
      in.video->byte_size() < (std::size_t)n_video * VPE * 2) {
    return fail("video rows are smaller than num_video_rows * patch elems");
  }
  // A training tap (Step::train) reads the plain block: dense attention
  // over the whole sequence, one rank's weights being the whole model's.
  if (in.train != nullptr) {
    if (in.stream_kv != nullptr) {
      return fail("a training forward cannot run streaming attention");
    }
    // On a rank of a split DiT (Config::tp) the tap keeps what this
    // rank's backward reads -- each block's input and modulation, the
    // final layer's -- all of it whole on every rank; the trainer's own
    // block forward (recompute: never) completes its partial sums itself.
    if (_vdn && in.video_grid_h > 0 && in.video_grid_w > 0) {
      return fail("a training forward cannot run VDN's hybrid attention");
    }
  }
  // ---- the streaming attention's preconditions ------------------------
  minimax_h3::StreamKv* const skv = in.stream_kv;
  bool stage_in_qkv = false;
  const bool sattn = skv != nullptr;
  const bool stream_commit = sattn && in.stream_commit;
  minimax_h3::StreamKv::CommitPlan splan;
  if (in.stream_commit && !sattn) {
    return fail("stream_commit names no stream_kv");
  }
  if (sattn) {
    if (!skv->ready() || skv->layers() != c.n_layers) {
      return fail(fmt("streaming attention: the cache holds {} layers, the "
                      "model {}", skv->layers(), c.n_layers)());
    }
    // [text | audio | video] and nothing else: the split attention reads
    // rows [0, n_text) as the prompt and everything after as media.
    if (n_cond > 0 || L.num_condition_audio_rows > 0 ||
        L.audio_start != n_text ||
        (n_video > 0 && L.video_start != n_text + n_audio) ||
        n_text + n_audio + n_video != seq) {
      return fail("streaming attention needs a [text | audio | video] "
                  "layout with no conditioning rows");
    }
    if (!_steel_ok || !_head_rows.valid()) {
      return fail("streaming attention needs the steel flash kernel and "
                  "copy_rect_wide_f16");
    }
    // Staging lives in the q|k|v scratch (StreamKv::adopt_staging) when
    // nothing else writes that scratch inside the attention window -- the
    // ANE's q|k|v rows land in it asynchronously -- else apart. A run
    // names the width up front (set_scratch_floor); a forward only ever
    // raises it.
    stage_in_qkv = _ane_qkv == nullptr &&
                   std::getenv("VPIPE_H3_STAGING_APART") == nullptr;
    if (stage_in_qkv) {
      _qkv_floor_elems =
          std::max(_qkv_floor_elems, skv->staging_bytes(seq) / 2);
    } else if (!skv->ensure_staging(seq)) {
      return fail("streaming attention: cannot allocate the K/V staging");
    }
    if (stream_commit) {
      std::string perr;
      if (!skv->plan_commit(n_text, n_audio, n_video, &splan, &perr)) {
        return fail(perr);
      }
    }
    // A cache on disk starts reading block 0's rows now, under everything
    // the forward does before its first block.
    {
      std::string perr;
      if (!skv->begin_forward(stream_commit ? &splan : nullptr, &perr)) {
        return fail(perr);
      }
    }
  }
  if (in.text->byte_size() < (std::size_t)n_text * c.text_dim * 2) {
    return fail("text conditioning is smaller than num_text_rows * text_dim");
  }
  if (in.text_shift != nullptr && !in.text_shift->empty() &&
      in.text_shift->byte_size() < (std::size_t)c.hidden * 2) {
    return fail("a dial's shift is narrower than the hidden size");
  }
  // What the FIRST forward spends before it can report a single block.
  // It is not small and it was not visible: the bar opens, the AdaLN
  // bake logs, and then nothing says anything until block 0. Every term
  // below is paid once per run, and each is a different thing to fix, so
  // they are reported apart rather than as one number.
  using PClock = std::chrono::steady_clock;
  const auto p_t0 = PClock::now();
  auto p_ms = [](PClock::time_point a, PClock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
  };
  // The VDN branch carves its scratch out of the attention arena, so
  // the arena has to be sized for it -- and HERE is the only place that
  // can still happen, since the next line allocates it. Zero with no
  // branch, with no video grid, and when the window covers the clip and
  // the linear half does not run. At THIS forward's reach: a step's own
  // (vdn_range_steps) decides the cover, and the request's would leave a
  // step that turns the linear half on with no floor at all.
  std::size_t vdn_arena = 0;
  (void)vdn_scratch_bytes(L, in.video_grid_h, in.video_grid_w, n_text,
                          &vdn_arena, in.vdn_radius);
  _vdn_arena_asked = vdn_arena;
  // A LONG SEQUENCE'S MAIN BLOCKS RUN IN ROW BANDS (band_rows): every
  // row's residual and q / k / v held, one band of the rest. Decided here,
  // with the layout: a path that needs the whole sequence's buffers keeps
  // them -- streaming attention, VDN's branch, the in-place q/k/v layout,
  // a head-major output, no steel kernels.
  // THE PROMPT TAKES AS MANY BANDS AS IT NEEDS. An in-context refine
  // presents its draft clip to the conditioner (two frames a cell), so
  // its prompt grows with the clip -- ~12k rows at 2K x 15 s, past a
  // band. Its main blocks band as any long sequence's do (nothing in a
  // band is the prompt's alone; Sage's int8 P*V keeps the prompt's,
  // conditioning's and soundtrack's query blocks on the int8 QK in
  // whichever bands they fall), and the text refiner runs in bands of
  // its own (text_band_rows) rather than whole in a band's scratch. A
  // RANK does so only when its share says both may (band_for): its peer
  // cuts the bands it cuts.
  int band = forward_band(seq, n_text);
  if (sattn) { band = 0; }
  // THE VIDEO TOKEN ATTENTION MAP (Step::video_map). Banded where the
  // forward bands -- every band's attention over every key, its query
  // blocks walking the map's block list -- else on the whole sequence.
  // VDN's window and streaming attention each replace the same
  // attention, so neither runs beside it. SOL-ATTN AND SPARK-ATTN COMPOSE
  // with it: each evaluates only what the map covers -- one rectangular
  // call a run of frames whose map rows agree, over the rows outside the
  // video and the frames the run may attend (encode_vm_sparse_), the
  // rows outside the video on the masked kernel -- as each would inside
  // one generation of a chunked group.
  const bool vmask_on = in.video_map != nullptr && !in.video_map->empty();
  // Pins following their chunk (Step::video_map_pins): the masked
  // pipelines built with has_frame_pins (313), and only then -- a map
  // without them runs the frame map's own code.
  const bool vm_pins = vmask_on && in.video_map_pins > 0;
  const int vm_tpf = in.video_grid_h * in.video_grid_w;
  if (vmask_on) {
    if (vm_tpf <= 0 || L.num_video_rows <= 0 ||
        L.num_video_rows % vm_tpf != 0) {
      return fail("a video attention map needs the generated video's "
                  "latent grid");
    }
    const std::size_t F = (std::size_t)(L.num_video_rows / vm_tpf);
    const int np = in.video_map_pins;
    const std::size_t FA = F + (std::size_t)std::max(0, np);
    if (np < 0 || in.video_map->size() != FA * FA) {
      return fail(fmt("the video attention map is {} entries for {} latent "
                      "frames and {} pins ({} x {})", in.video_map->size(),
                      F, np, FA, FA)());
    }
    // A pin's rows are a run of rows outside the generated video, one
    // latent frame's each, in the pins' order.
    if (np > 0 &&
        (in.video_map_pin_row < 0 ||
         (long long)in.video_map_pin_row + (long long)np * vm_tpf >
             (long long)L.video_start)) {
      return fail(fmt("the video attention map's {} pins at row {} do not "
                      "lie before the generated video (row {})", np,
                      in.video_map_pin_row, L.video_start)());
    }
    if (sattn || _vdn) {
      return fail("a video attention map runs with neither streaming "
                  "attention nor VDN's hybrid attention: each replaces the "
                  "same attention");
    }
    if (_spark && !_spark->rect_available()) {
      return fail("spark_attn under a video attention map needs the "
                  "rectangular Spark kernels (spark_route_rect), which this "
                  "host's library does not carry");
    }
    if (!_steel_ok) {
      return fail("a video attention map needs the steel flash kernel");
    }
  }
  const int tband = text_band_rows(c, n_text, band);
  // THE WHOLE-SEQUENCE BLOCK'S LONGEST SEQUENCE (whole_rows_max). Its
  // thread-an-element passes -- modulation, gate, residual, the
  // feed-forward's SwiGLU -- count in an int and run in row bands of
  // elt_rows() (the SwiGLU had run as one grid of rows x ffn and read
  // the wrong rows past 2^31 of them: from row 149,796 at H3's 14,336); what
  // still counts in 32 bits is VDN's branch. The banded block addresses
  // any length; a request that keeps the whole sequence (the Neural
  // Engine's share, VDN's branch, streaming attention, a rank told no
  // prompt bands) past the line is refused here rather than run wrong.
  // VDN's hybrid attention, for this forward. Off unless a branch is
  // attached AND the caller named the target video's grid: the window
  // is over whole frames and the short conv is a (t, h, w) stencil, and
  // neither can be recovered from a row count.
  const bool vdn_on = (bool)_vdn && in.video_grid_h > 0
                      && in.video_grid_w > 0 && L.num_video_rows > 0
                      && !sattn;
  // A CONTROLNET's condition (attach_control): its stream runs beside the
  // stack, a main block's arithmetic with the reference's dense
  // attention, so nothing that replaces or splits the attention or the
  // block may run with it.
  if (in.control != nullptr) {
    if (!_ctl_on) {
      return fail("a control condition and no ControlNet attached");
    }
    if (sattn || vdn_on || in.train != nullptr || c.tp.active()) {
      return fail("a ControlNet runs with none of streaming attention, "
                  "VDN's hybrid attention, a training tap or a split DiT");
    }
    const std::size_t want =
        L.video_indices.size() * (std::size_t)c.hidden * 2;
    if (in.control->byte_size() < want) {
      return fail("the control condition holds fewer rows than the "
                  "layout's video rows");
    }
    for (const auto* m : in.more_controls) {
      if (m == nullptr || m->byte_size() < want) {
        return fail("a further control condition holds fewer rows than "
                    "the layout's video rows");
      }
    }
  } else if (!in.more_controls.empty()) {
    return fail("further control conditions and no first one");
  }
  const int whole_max = whole_rows_max(c, vdn_on);
  if (band == 0 && seq > whole_max) {
    return fail("a " + std::to_string(seq) + "-row sequence is too long "
                "for the whole-sequence blocks this request runs (at "
                "most " + std::to_string(whole_max) + " rows): "
                "without the Neural Engine's share, VDN's branch and "
                "streaming attention its blocks run in row bands, which "
                "take any length");
  }
  _last_band = band;
  _last_text_band = tband;
  if (!ensure_scratch_(seq, n_text, n_t, vdn_arena, band)) {
    return fail("activation allocation failed (out of GPU memory)");
  }
  if (stage_in_qkv &&
      !skv->adopt_staging(_s.qkv, skv->capacity() + seq)) {
    return fail("streaming attention: the q|k|v scratch cannot hold the "
                "K/V staging");
  }
  const auto p_scratch = PClock::now();
  // Re-arm growth for this forward. The per-forward flag is what stops
  // the budget being re-queried for every one of 50 blocks once the
  // answer is no; the RATCHET (_resid_ceiling) is what survives across
  // forwards, so a set that was cut back does not simply refill next
  // step. Scratch is allocated by now, so what the budget reports here
  // already has it subtracted.
  // Also where the box gets to answer back: nothing else in the process
  // can tell this that the OS has started swapping, and by the time it
  // has, every admission since is costing more than it saves.
  // ensure_scratch_() ran above, so the activations the stage told us to
  // reserve for are ALREADY allocated and already out of the budget read
  // on the next line. Declaring them keeps the gate from demanding room
  // for them twice; what is left of the reserve is the part still to be
  // found, which is the peers after the denoise (the VAE decode).
  // The scratch is allocated by now, so it can take its place in the
  // pool BEFORE this forward's block admissions start asking for room.
  // Order matters: the blocks are the shed-able half.
  if (_wire.on()) {
    // RETRY A COLLAPSED POOL at the top of each forward -- after this
    // model's own refusal once the box has freed a block's worth, and a
    // ceiling someone else collapsed once per run. See WiredPool::retry.
    // The residency policy stopped growing when the pool ran out, and it
    // cannot see that the pool moved: the same "the ground moved" case the
    // AdaLN bake uses.
    if (_wire.retry(_mc, resident_block_bytes_())) {
      _resid.note_landscape_changed();
    }
    wire_fixed_(true);
  }
  // A stack residency has kept whole needs its slots no more.
  (void)release_idle_slots();
  _resid.note_reserve_allocated(
      scratch_bytes(c, seq, n_text, n_t, uses_dequant_scratch(), false, 0,
                    0, _f8_widen));
  const auto mbudget = _mc->memory_budget();
  _resid.begin_forward(mbudget, [this]() -> std::size_t {
    return evict_tail_block_();
  });
  // Then the measurement that actually finds the limit: are the blocks
  // we kept still in RAM? Anything less means a pin has failed and this
  // box holds less than it was asked to, so one block goes back.
  //
  // Gated on the cheap signal -- our OWN compressed footprint moving --
  // because the walk costs ~57 ms per 4.3 GB and a healthy run would pay
  // it every step to be told nothing.
  bool shortfall = false;
  if (_resid.count() > 0 &&
      _resid.self_compression_grew(mbudget.self_compressed)) {
    std::size_t examined = 0, incore = 0, paged_out = 0;
    resident_pages_(&examined, &incore, &paged_out);
    if (examined > 0 && incore < examined) {
      shortfall = true;
      std::size_t freed = _resid.note_weight_residency(
          examined, incore, [this]() -> std::size_t {
            return evict_tail_block_();
          });
      // Nothing left outside the pinned prefix and the pages are still
      // leaving RAM: the prefix itself is what does not fit, so give one
      // of it back rather than sit in the thrash it was meant to prevent.
      if (_mc->session() != nullptr) {
        _mc->session()->log_normal(fmt(
            "MetalMiniMaxH3Transformer: resident weights are only {}% in "
            "RAM ({} of {} sampled pages paged out, {} MB wired) -- "
            "released {} MB, now {} blocks resident",
            (int)(100.0 * (double)incore / (double)examined),
            paged_out, examined, _wire.wired_bytes() >> 20, freed >> 20,
            _resid.count()));
      }
    }
  }
  // Nothing of ours had left RAM this step -- either the walk said so or
  // there was no compression to make it worth walking. Enough of these
  // in a row lifts the ratchet by a block, so a shed taken during a
  // momentary squeeze (the AdaLN bake is the worst of them, and it ENDS
  // by handing back 13 GB) is not the last word on the whole run.
  if (!shortfall) { _resid.note_healthy_forward(); }
  const auto p_resid = PClock::now();
  Scratch& s = _s;
  // Measure the GEMM tile for THIS sequence length, before the stream
  // opens -- the tuner needs its own command buffers, and the answer has
  // to be in hand before the first block encodes.
  tune_qmm_(seq);
  const auto p_tune = PClock::now();

  Velocity out;
  // A commit writes no velocity at all; an audio-only forward has none
  // for video.
  if (!stream_commit) {
    if (n_video > 0) {
      out.video = _mc->make_shared_buffer((std::size_t)n_video * VPE * 2);
    }
    if (n_audio > 0) {
      out.audio = _mc->make_shared_buffer((std::size_t)n_audio * AC * 2);
    }
    if ((n_video > 0 && out.video.empty()) ||
        (n_audio > 0 && out.audio.empty())) {
      return fail("velocity allocation failed");
    }
  }

  build_rope_(L, s.rcos, s.rsin);
  // A baked schedule replaces every AdaLN projection with a slice of a
  // precomputed table. It needs the step to say WHICH slice, so a Step
  // that does not name its schedule entry falls back to computing the
  // modulation, whatever the model holds.
  const bool baked = adaln_baked() && in.schedule_index >= 0 &&
                     (std::size_t)in.schedule_index < _adaln_row0.size() &&
                     _adaln_nt[(std::size_t)in.schedule_index] == n_t;
  if (adaln_baked() && !baked) {
    return fail(fmt("schedule_index {} does not name a baked step with {} "
                    "timesteps (the schedule has {})", in.schedule_index,
                    n_t, _adaln_row0.size())());
  }
  // A rank holds no AdaLN projection (load()): it runs baked or not at
  // all.
  if (!baked && c.tp.active() && !c.pruned()) {
    return fail("a rank of a split DiT runs the AdaLN bake (bake_adaln) "
                "-- it holds no AdaLN projection");
  }
  // The step's first row in every baked table.
  const std::size_t brow =
      baked ? (std::size_t)_adaln_row0[(std::size_t)in.schedule_index] : 0;
  // ALWAYS, even baked. Baking removes the AdaLN projection's need for
  // it, but not the adaln ADAPTER's: that is applied per forward (so
  // lora_scale stays live) and reads temb as its input. Skipping it here
  // left the adapter projecting from an uninitialized scratch -- which
  // produced plausible numbers, not a crash, and showed up only as the
  // baked and unbaked paths disagreeing once an adapter was attached.
  // It costs a host pass over n_t rows, which is nothing.
  // An adapted embedding on a PRUNED DiT is only half on the curve; the
  // rest is the bake's, and without it the model runs a different AdaLN.
  if (c.pruned() && pruned_projects_() && !baked) {
    return fail("an adapter moves this pruned DiT's timestep embedding off "
                "its curve, and that part comes from a baked schedule "
                "(bake_adaln), which this step does not name");
  }
  if (!time_embed_(*in.timesteps, in.endpoints, s.temb)) {
    return fail("timestep embedding failed");
  }
  // PRUNED: the curve points the AdaLN projections read, in f32 -- fresh
  // every forward, as the curve branches' are below.
  if (c.pruned()) {
    std::vector<float> pts;
    if (!time_embedding(*in.timesteps, in.endpoints, &pts)) {
      return fail("pruned AdaLN points failed");
    }
    _pcoords = _mc->make_shared_buffer(pts.size() * 4);
    if (_pcoords.empty()) { return fail("pruned AdaLN points allocation"); }
    std::memcpy(_pcoords.contents(), pts.data(), pts.size() * 4);
    // DWD: the features' modulation, [n_t, 2H] bf16 [scale | shift] --
    // the reference's dwd_norm_out, linear(silu(c)) + b on the point it
    // casts to bf16 (MiniMaxH3DWDAdaLayerNormOut), summed in f32.
    if (in.dwd_features) {
      const int ds = dwd_slot();
      if (ds < 0) {
        return fail("DWD features asked of a DiT with no live DWD adapter");
      }
      const std::vector<float>& wn = _lora[(std::size_t)ds].dwd_norm;
      const int FD = 2 * H;
      const int R = c.time_dim;
      if (wn.size() != (std::size_t)FD * (R + 1) ||
          pts.size() != (std::size_t)n_t * R) {
        return fail("the DWD modulation does not fit this DiT");
      }
      _dwd_mod = _mc->make_shared_buffer((std::size_t)n_t * FD * 2);
      if (_dwd_mod.empty()) { return fail("DWD modulation allocation"); }
      auto* dm = static_cast<std::uint16_t*>(_dwd_mod.contents());
      for (int i = 0; i < n_t; ++i) {
        float sv[kMaxCurveDim];
        for (int k = 0; k < R; ++k) {
          const float pb = bf16_to_f32_(
              f32_to_bf16_(pts[(std::size_t)i * R + (std::size_t)k]));
          sv[k] = silu_bf16_(pb);
        }
        for (int n = 0; n < FD; ++n) {
          float acc = wn[(std::size_t)FD * R + (std::size_t)n];
          for (int k = 0; k < R; ++k) {
            acc += wn[(std::size_t)n * R + (std::size_t)k] * sv[k];
          }
          dm[(std::size_t)i * FD + (std::size_t)n] = f32_to_bf16_(acc);
        }
      }
    }
  } else if (in.dwd_features) {
    return fail("DWD features need ComfyUI's pruned DiT");
  }
  // The curve branches' c(t), one block of n_t rows per curve slot. The
  // buffer is fresh every forward: the last one's command buffers may
  // still be reading the old.
  {
    int n_curve = 0;
    for (const LoraSlot& sl : _lora) { n_curve += sl.curve.empty() ? 0 : 1; }
    _curve_n_t = 0;
    if (n_curve > 0) {
      _curve_coords = _mc->make_shared_buffer((std::size_t)n_curve * n_t * 32);
      if (_curve_coords.empty()) { return fail("curve coords allocation"); }
      auto* cp = static_cast<float*>(_curve_coords.contents());
      int ci = 0;
      for (const LoraSlot& sl : _lora) {
        if (sl.curve.empty()) { continue; }
        curve_coords(sl.curve.table, sl.curve.knots, *in.timesteps,
                     cp + (std::size_t)(ci++) * n_t * 8);
      }
      _curve_n_t = n_t;
    }
  }
  {
    const std::vector<int> adaln =
        h3::build_adaln_indices(L, *in.row_timestep_index);
    if ((int)adaln.size() != seq) { return fail("adaln index build failed"); }
    std::memcpy(s.adaln_idx.contents(), adaln.data(), (std::size_t)seq * 4);
    std::memcpy(s.tstep_idx.contents(), in.row_timestep_index->data(),
                (std::size_t)seq * 4);
  }

  const float scale = 1.0f / std::sqrt((float)HD);
  // The NAX kernel's tiles: bq=64/bk=32 against the ALU kernel's 32/16.
  // These feed the param block AND the dispatch grid, so they have to move
  // together with the function -- which is the whole of the difference.
  //
  // They are resolved BEFORE the param block is filled, and _attn_nax is
  // cleared here if the NAX function does not build, because a param block
  // filled for one tile and a kernel compiled for the other is not a
  // fallback -- it is a wrong answer. Falling back to the ALU steel kernel
  // (rather than letting the validity check below drop through to the
  // scalar sdpa) matters: the scalar path is O(seq^2) at a few percent of
  // peak, so at this model's sequences it is not a slow path but a hang.
  if (_attn_nax && (_attn_seq != seq || _attn_text != n_text)) {
    metal_compute::FunctionConstants probe;
    probe.set_bool(200, (seq % 64) == 0).set_bool(201, (seq % 32) == 0)
        .set_bool(300, false).set_bool(301, false).set_bool(302, false);
    if (!_lib_attn_nax.function("attn_steel_nax_h_bd128_bf16", probe).valid()) {
      _attn_nax = false;
    }
  }
  // (VDN's hybrid attention for this forward, vdn_on, is decided above,
  // where the whole-sequence block's length is checked.)
  // TWO SWITCHES, not one. The per-head softmax gate is part of the
  // hybrid's attention whatever the window does; the WINDOW and the
  // linear branch are a matched pair that turn off together when the
  // window reaches every frame. See _vdn_full_cover.
  const bool spans_off = std::getenv("VPIPE_VDN_NO_STEEL_SPANS") != nullptr;
  // THE WINDOW DECIDES THE TILES, so it is resolved before them -- the
  // block list, the param block and the dispatch grid are all built for
  // one BQ/BK and there is no arrangement in which they may disagree.
  //
  // Both steel kernels carry the has_spans specialisation now, so a
  // windowed forward no longer costs the matrix cores: the ALU kernel
  // masks 32x16 blocks and the NAX one 64x32, from the same closed-form
  // predicate. What is NOT arranged for is mixing them -- if the NAX
  // specialisation does not build, the whole forward drops to the ALU
  // tiles rather than running the window at one block size and the text
  // rows at another out of one param block.
  //
  // On a clip the window covers this builds a pipeline the forward will
  // not use, because full cover is only known after ensure_vdn_ below
  // and that needs the tiles this decides. It is one pipeline object per
  // geometry, and the alternative is a forward whose tile size depends
  // on a value computed from the tile size.
  if (vdn_on && !spans_off && _attn_nax
      && (_attn_spans_seq != seq || _attn_spans_nax != 1)) {
    metal_compute::FunctionConstants fc;
    fc.set_bool(200, (seq % 64) == 0).set_bool(201, (seq % 32) == 0)
        .set_bool(300, false).set_bool(301, false).set_bool(302, false)
        .set_bool(303, true);
    _fn_attn_spans =
        _lib_attn_nax.function("attn_steel_nax_h_bd128_bf16", fc);
    if (_fn_attn_spans.valid()) {
      _attn_spans_seq = seq;
      _attn_spans_nax = 1;
    } else {
      _attn_nax = false;
    }
  }
  const int A_BQ = _attn_nax ? 64 : 32;
  const int A_BK = _attn_nax ? 32 : 16;
  if (vdn_on && !ensure_vdn_(in, L, A_BQ, A_BK, err)) { return {}; }
  if (vmask_on &&
      !ensure_video_map_(L, vm_tpf, *in.video_map, in.video_map_pins,
                         in.video_map_pin_row, A_BQ, A_BK, err)) {
    return {};
  }
  // The whole-sequence block's masked attention, at the tiles chosen.
  const int vm_tag = (seq << 2) | (vm_pins ? 2 : 0) | (_attn_nax ? 1 : 0);
  if (vmask_on && band == 0 && _attn_vm_nax != vm_tag) {
    metal_compute::FunctionConstants fc;
    // The alignment flags are re-specialised per sequence below
    // (_attn_vm built for one is wrong for another), so the tag is the
    // sequence too.
    fc.set_bool(200, (seq % A_BQ) == 0).set_bool(201, (seq % A_BK) == 0)
        .set_bool(300, false).set_bool(301, false).set_bool(302, false)
        .set_bool(303, true).set_bool(312, true).set_bool(313, vm_pins);
    _fn_attn_vm = _attn_nax
                      ? _lib_attn_nax.function("attn_steel_nax_h_bd128_bf16",
                                               fc)
                      : _lib_attn.function("attn_steel_h_bd128_bf16", fc);
    _attn_vm_nax = vm_tag;
  }
  if (vmask_on && band == 0 && !_fn_attn_vm.valid()) {
    return fail("the video attention map's steel pipeline did not build");
  }
  // Binds the map to a masked dispatch whose first query row is `row0`
  // of the sequence (a band's, or 0): the block list from that row's
  // query block, the span parameters (no anchors, one list for every
  // head), the unread bounds slot, the table and the row.
  struct VmSpan { int vs, tpf, nf, anc, qb_stride; };
  const VmSpan vm_span{L.video_start, vm_tpf,
                       vm_tpf > 0 ? L.num_video_rows / vm_tpf : 0, 0, 0};
  auto bind_vm = [&](ComputeEncoder& e, int row0) {
    e.set_buffer(8, _vm_qb_off, (std::size_t)(row0 / A_BQ) * sizeof(int));
    e.set_buffer(9, _vm_qb_blocks);
    e.set_constant(10, vm_span);
    e.set_buffer(11, _vm_sp_bounds);
    e.set_buffer(23, _vm_table);
    e.set_constant(24, row0);
    const int pins[2] = {_vm_pin_row, _vm_pins};
    e.set_constant(25, pins);
  };
  // The key blocks a dispatch of the query rows [row0, row0 + n) visits
  // under the map, against the dense count.
  auto vm_attention_pairs = [&](int row0, int n) -> long long {
    const long long dense = (long long)n * seq;
    if (_vm_off.empty() || _vm_kb_dense == 0) { return dense; }
    const int q0 = row0 / A_BQ;
    const int q1 = std::min((int)_vm_off.size() - 1,
                            (row0 + n + A_BQ - 1) / A_BQ);
    const long long nk = (seq + A_BK - 1) / A_BK;
    const long long vis = (long long)_vm_off[(std::size_t)q1] -
                          _vm_off[(std::size_t)q0];
    const long long all = (long long)(q1 - q0) * nk;
    return all > 0 ? (long long)((double)dense * (double)vis / (double)all)
                   : dense;
  };
  const bool vdn_linear = vdn_on && !_vdn_full_cover;
  // SOL-ATTN AND THE VDN LINEAR BRANCH ARE EXCLUSIVE, and it is a
  // correctness rule rather than a policy. VDN's two halves PARTITION
  // the keys -- a windowed softmax plus a linear recurrence carrying
  // exactly its complement -- so approximating the softmax half would
  // leave the two describing different key sets, and the frames the
  // routing dropped would be counted by neither.
  //
  // ...AND IT MUST BE OFF WHEN IT WOULD ROUTE NOTHING. `sol_on` forces
  // the unfused head-major path below, so leaving it true with every
  // layer excluded would move the whole stack off the steel kernel to
  // run exactly the same dense attention by a slower route and with
  // different rounding. `dense_layers >= n_layers` is a legitimate
  // setting (it is the ablation that says the filter works), so it has
  // to mean "unchanged model", not "same answer, different kernel".
  const bool sol_on = (bool)_sol && !vdn_linear && !vmask_on &&
                      !in.dense_attention &&
                      c.sol.dense_layers < c.n_layers && !sattn &&
                      in.train == nullptr;
  // SPARK, on Sol's terms, plus its own floor: a forward shorter than
  // min_tokens, or one whose video segment the kernels cannot place,
  // stays dense (the release's crossover; a model that asked for it gets
  // the dense answer it would have got there anyway).
  const bool spark_on =
      (bool)_spark && !vdn_linear && !vmask_on && !in.dense_attention &&
      c.spark.dense_layers < c.n_layers && !sattn && in.train == nullptr &&
      seq >= c.spark.min_tokens &&
      MetalSparkAttention::supports(seq, L.video_start, L.num_video_rows,
                                    c.head_dim);
  // ...AND UNDER A VIDEO ATTENTION MAP, on the same terms: the map's runs
  // through Sol or Spark (encode_vm_sparse_) on their routed layers, the
  // map's masked kernel on the rest. `sol_on` / `spark_on` stay false
  // there, so nothing of their whole-sequence paths runs.
  const bool vm_sol =
      vmask_on && (bool)_sol && !in.dense_attention &&
      c.sol.dense_layers < c.n_layers && in.train == nullptr;
  const bool vm_spark =
      vmask_on && (bool)_spark && !in.dense_attention &&
      c.spark.dense_layers < c.n_layers && in.train == nullptr &&
      seq >= c.spark.min_tokens;
  const bool vm_sparse = vm_sol || vm_spark;
  const int vm_dense_layers =
      vm_spark ? c.spark.dense_layers : c.sol.dense_layers;
  if (_spark) {
    if (_spark_total > 0 && _mc->session() != nullptr) {
      _mc->session()->log_normal(fmt(
          "[h3-dit] Spark-Attn kept {} of {} key blocks exact ({:.1f}%) "
          "over the PREVIOUS forward", _spark_exact, _spark_total,
          100.0 * (double)_spark_exact / (double)_spark_total));
    }
    _spark_exact = _spark_total = 0;
  }
  _spark_fwd = c.spark;
  if (in.spark_routing) { _spark_fwd.topk_ratio = in.spark_topk; }
  _sol_fwd = c.sol;
  if (in.sol_routing) {
    _sol_fwd.tau = in.sol_tau;
    _sol_fwd.thresh =
        in.sol_exact ? sol::Threshold::kExact : sol::Threshold::kDiag;
  }
  // SAGE IS A KERNEL VARIANT, not a second attention: it needs the
  // matrix-core steel entry, because the int8 fragment MMA only exists
  // there. `_attn_nax` is resolved further down, so this is re-tested at
  // the point the functions are built rather than assumed here.
  const bool sage_want = (bool)_sage && c.sage.enabled && !in.sage_off &&
                         c.sage.dense_layers < c.n_layers && !sattn &&
                         in.train == nullptr;
  // THE QUERY TILE, once the three specialisations that own the tile size are
  // known. DENSE-ONLY: the spans block list, Sage's int8 scale arrays and
  // Sol's blocks are each built for one query tile, so a forward using any of
  // them stays at BQ 64. The probe itself runs at most once per model, on the
  // first forward long enough for the wide tile to matter.
  const bool tile_dense =
      !vdn_on && !vmask_on && !sol_on && !spark_on && !sage_want &&
      !sattn;
  tune_attn_tile_(seq, tile_dense);
  // BUILT whenever the wide tile may run: latched to 128, or still probing,
  // which alternates whole blocks between the two and so needs both pairs.
  const bool wide_tile = _attn_nax && tile_dense && seq >= kAttnBqMinRows &&
                         (_attn_bq == 128 || !_attn_tile_latched);
  if (sol_on) {
    // LEND SOL THE TWO BUFFERS THAT ARE DEAD WHILE IT RUNS, and it
    // stops allocating a second attention's worth of scratch.
    //
    // Sol reads HEAD-MAJOR q/k/v, so with it on the fused spellings are
    // off and the trope has already copied the projection out by the
    // time it is called: `s.qkv`, three attention windows wide, is then
    // dead until the feed-forward writes over it -- which is the same
    // observation the FF below already makes about it. And the arena's
    // LAST window is dead too: Sol writes its output into `oh`, and
    // `ob` is not touched until the transpose that follows.
    //
    // MEASURED at 56 heads x 14861 rows: 852 MB lent against 489 MB
    // wanted, so what Sol costs the process is its pinned few hundred
    // bytes. See MetalSolAttention::set_arena.
    const std::size_t win = (std::size_t)seq * (std::size_t)I * 2;
    _sol->set_arena(_s.qkv,
                    _s.attn.byte_size() >= 5 * win
                        ? _s.attn.subview(4 * win, win)
                        : metal_compute::SharedBuffer{});
  }
  // AND SAGE'S, out of the same buffer when Sol has not taken it. The
  // size comes from sage_lend_bytes_ so the preflight and the carve
  // agree; 0 there means it allocates its own and the estimate says so.
  if (_sage) {
    const std::size_t lend = sage_lend_bytes_(seq);
    _sage->set_arena(lend > 0 && _s.qkv.byte_size() >= lend
                         ? _s.qkv.subview(0, lend)
                         : metal_compute::SharedBuffer{},
                     metal_compute::SharedBuffer{});
  }
  const bool steel_spans = vdn_linear && _steel_ok && !spans_off;
  // WHAT THE ROUTING KEPT, reported here and reset here, and both for
  // the same reason: this is the only point at which the counter is both
  // COMPLETE and FINISHED. It is written by the GPU and read on the
  // ENCODE thread, so mid-forward it holds a partial total; and it
  // accumulates over every routed layer, so it has to be read before it
  // is cleared. Reading it at the last block instead reported one
  // layer's total against every layer's count -- 78.4% for three layers
  // that each kept 26.1%. What is printed is therefore the PREVIOUS
  // forward, complete; a diagnostic may lag, it may not misattribute.
  //
  // Realized sparsity is a property of the ACTIVATIONS, not of tau: a
  // clustered synthetic fixture routes to 14% where a real H3 block
  // routes to 26% at the same tau, and that gap is the difference
  // between a projection and a measurement.
  if ((sol_on || vm_sol) && _sol) {
    const long long layers = c.n_layers - c.sol.dense_layers;
    // A banded forward routes several calls a layer, so the total is
    // what the calls themselves routed; a whole one, one call a layer.
    const long long tot =
        _sol_routed_total > 0
            ? _sol_routed_total
            : _sol->total_blocks() * (layers > 0 ? layers : 1);
    const long long got = sol_kept_now_();
    if (tot > 0 && got > 0 && _mc->session() != nullptr) {
      _mc->session()->log_normal(fmt(
          "[h3-dit] Sol-Attn kept {} of {} key blocks exact ({:.1f}%) over "
          "{} routed layers of the PREVIOUS forward", got, tot,
          100.0 * (double)got / (double)tot, layers));
    }
    _sol->reset_counts();
    if (_sol_tail) { _sol_tail->reset_counts(); }
    for (auto& o : _vm_sols) { o->reset_counts(); }
  }
  _sol_routed_total = 0;
  if (_sol) { _sol_flops.begin(); }
  _vdn_blocks_run = 0;
  bool use_steel = _steel_ok;
  // Without the block-sparse kernel the window falls to sdpa_spans_f16,
  // which reads HEAD-MAJOR q/k/v -- the unfused layout -- so that arm
  // has to give up steel's fused spellings too. It is kept reachable
  // (VPIPE_VDN_NO_STEEL_SPANS) because it is the verified reference the
  // steel path is checked against, and the two must be A/B-able in one
  // process.
  if (vdn_linear && !steel_spans) { use_steel = false; }
  // Read ONCE per forward: the A/B setter can change it between two, and
  // the cached AttnParams below are tagged with the value they were
  // filled for.
  // SOL AND i8_gemm ARE INDEPENDENT, and this is the line where someone
  // would expect them to collide. They do not: i8_gemm chooses how the
  // block's GEMMs are computed -- qkv, the FF pair, the out projection --
  // and Sol chooses how the ATTENTION between them is computed. Neither
  // reads the other's state, and `fused_attn` below is an attention-side
  // LAYOUT, not a GEMM one: the qkv GEMM writes s.qkv the same way
  // either way, and the trope after it is what Sol needs. So the two can
  // be enabled together, and the only thing Sol costs is the in-place
  // fused qkv read, which is an attention optimisation i8_gemm never
  // used.
  //
  // SOL UNFUSES THE PROJECTION; IT DOES NOT TURN STEEL OFF. Sol reads and
  // writes HEAD-MAJOR, so the trope has to run -- but the layers Sol
  // does NOT route still want the steel kernel, and steel reads
  // head-major perfectly well (its strides are a parameter).
  //
  // Turning `use_steel` off instead, which is what this did first, sends
  // every dense layer to the SCALAR sdpa kernel. MEASURED: 3459 ms a
  // block became 66000, and the cost is entirely in the layers Sol never
  // touched -- skipping every one of Sol's own dispatches changed
  // nothing. A knob that makes the layers it excludes 19x slower is not
  // an accelerator, and it looked exactly like the new kernels being
  // slow.
  // The streaming split reads HEAD-MAJOR q/k/v and writes a head-major
  // o, exactly as Sol does, so it unfuses the same way.
  const int fused_attn =
      (sol_on || spark_on || sattn || vm_sparse) ? 0 : _fused_attn;
  // The FUNCTIONS depend on the sequence lengths alone; the PARAMS also
  // depend on which layout attention is reading, and the A/B setter
  // flips that between forwards. Kept apart so toggling the layout does
  // not rebuild two pipeline states -- an A/B that pays a rebuild in one
  // arm and not the other is measuring the rebuild.
  // Resolved HERE and not where sage_want was: the int8 QK exists only
  // in the matrix-core entry point, and `_attn_nax` is settled above.
  const bool sage_on = sage_want && _attn_nax;
  // Sage under the map on the whole sequence: the whole sequence's int8
  // pipelines are built MASKED (has_spans + has_frame_map), as a banded
  // forward's are. Nothing else reads them while the map is on.
  const int vm_i8 = vmask_on && band == 0 ? (vm_pins ? 2 : 1) : 0;
  const bool attn_dirty = _attn_seq != seq || _attn_text != n_text
                          || _attn_vm_i8_built != vm_i8
                          || _attn_nax_built != (_attn_nax ? 1 : 0)
                          || _attn_sage_built != (sage_on ? 1 : 0)
                          || _attn_pv8_built != (pv8_on ? 1 : 0)
                          // ...and the band's first video block, the layout's
                          || (pv8_on && _attn_band_nb != 0 &&
                              _attn_band_nb !=
                                  (L.video_start + A_BQ - 1) / A_BQ)
                          // ...AND the query tile, which is NOT a function of
                          // the sequence: a spans / Sol / Sage forward at some
                          // length leaves the wide pair unbuilt, and a later
                          // DENSE forward at that same length would otherwise
                          // find `_attn_bq128_seq` stale and quietly stay at
                          // BQ 64 for the rest of the run.
                          || _attn_wide_built != (wide_tile ? 1 : 0);
  if (use_steel && (attn_dirty || _attn_fused != fused_attn)) {
    // C++ mirror of mlx::steel::AttnParams, as in the sibling DiTs. Two
    // shapes only, and both are SQUARE: this model has no
    // cross-attention, so the refiner attends over the text rows and
    // every main block over the whole packed sequence.
    struct P {
      int B, H, D, qL, kL, gqa_factor;
      float scale;
      int NQ, NK, NQ_aligned, NK_aligned, qL_rem, kL_rem, qL_off;
      std::int64_t Q_strides[3], K_strides[3], V_strides[3], O_strides[3];
    };
    // The tile `fill` writes for. A_BQ for the dense/text/spans block; set
    // to 128 around the wide pair's fill below.
    int A_BQ_used = A_BQ;
    auto fill = [&](SharedBuffer& pb, int qL) {
      auto* p = static_cast<P*>(pb.contents());
      p->B = 1; p->H = NH; p->D = HD;
      p->qL = qL; p->kL = qL;
      p->gqa_factor = 1; p->scale = scale;
      p->NQ = (qL + A_BQ_used - 1) / A_BQ_used;
      p->NK = (qL + A_BK - 1) / A_BK;
      p->NQ_aligned = qL / A_BQ_used; p->NK_aligned = qL / A_BK;
      p->qL_rem = qL - p->NQ_aligned * A_BQ_used;
      p->kL_rem = qL - p->NK_aligned * A_BK;
      p->qL_off = 0;
      // Head-major [H, qL, D], the layout the transposes produce.
      const std::int64_t hm[3] = {(std::int64_t)NH * qL * HD,
                                  (std::int64_t)qL * HD, HD};
      if ((fused_attn & kFusedAttnQkv) != 0) {
        // Q, K and V ARE the fused projection, addressed in place: a row
        // is 3*I apart, a head QKV_HSTRIDE apart within the row, and the
        // head_dim channels are contiguous, which is the one thing the
        // BlockLoader actually requires. Which of the two groupings the
        // checkpoint uses is already in QKV_HSTRIDE, so both are covered
        // by the same three numbers. The q/k/v base offsets are applied
        // at the BIND, not here -- steel has no field for them.
        p->Q_strides[0] = (std::int64_t)qL * 3 * I;
        p->Q_strides[1] = QKV_HSTRIDE;
        p->Q_strides[2] = 3 * I;
      } else {
        for (int i = 0; i < 3; ++i) { p->Q_strides[i] = hm[i]; }
      }
      for (int i = 0; i < 3; ++i) {
        p->K_strides[i] = p->Q_strides[i];
        p->V_strides[i] = p->Q_strides[i];
      }
      if ((fused_attn & kFusedAttnOut) != 0) {
        // O goes straight back into [rows, I], head h at column h*HD --
        // the layout the out projection reads. Unlike the q/k/v side
        // this asks nothing of the loaders: it is the kernel's final
        // store, of exactly the bytes it was storing anyway.
        p->O_strides[0] = (std::int64_t)qL * I;
        p->O_strides[1] = HD;
        p->O_strides[2] = I;
      } else {
        for (int i = 0; i < 3; ++i) { p->O_strides[i] = hm[i]; }
      }
    };
    fill(_attn_p_main, seq);
    fill(_attn_p_text, n_text);
    _attn_fused = fused_attn;
    auto build = [&](int qL, bool spans, bool i8, bool vm = false) {
      metal_compute::FunctionConstants fc;
      fc.set_bool(200, (qL % A_BQ) == 0).set_bool(201, (qL % A_BK) == 0)
          .set_bool(300, false).set_bool(301, false).set_bool(302, false)
          .set_bool(303, spans || vm).set_bool(312, vm)
          .set_bool(313, vm && vm_pins)
          .set_bool(sage::kQkInt8Constant, i8);
      // The int8 P*V rides on the int8 QK's function only: its operands
      // come from the same prologue, and only when it ran.
      MetalSageAttention::pv8_constants(fc, i8 && pv8_on);
      return _attn_nax
                 ? _lib_attn_nax.function("attn_steel_nax_h_bd128_bf16", fc)
                 : _lib_attn.function("attn_steel_h_bd128_bf16", fc);
    };
    if (attn_dirty) {
      // TWO instantiations of the main entry, not one. The leading
      // `dense_layers` blocks run the f16 kernel and the rest the int8
      // one, so both have to exist for the same sequence -- and the
      // refiner's text attention is never routed to Sage (it is a
      // prompt, not a video sequence), so it is built dense only.
      _fn_attn_main = build(seq, false, false);
      _fn_attn_text = build(n_text, false, false);
      // THE WIDE TILE'S OWN PAIR. Its NQ / NQ_aligned / qL_rem differ from
      // the BQ 64 block, and the text and spans paths read that one, so it
      // gets a parameter buffer of its own rather than a shared one edited
      // per dispatch.
      if (wide_tile) {
        if (_attn_p_main_bq128.empty()) {
          _attn_p_main_bq128 = _mc->make_shared_buffer(sizeof(P));
        }
        if (!_attn_p_main_bq128.empty()) {
          const int save_bq = A_BQ_used;
          A_BQ_used = 128;
          fill(_attn_p_main_bq128, seq);
          A_BQ_used = save_bq;
          metal_compute::FunctionConstants fc128;
          fc128.set_bool(200, (seq % 128) == 0)
              .set_bool(201, (seq % A_BK) == 0)
              .set_bool(300, false).set_bool(301, false).set_bool(302, false)
              .set_bool(303, false)
              .set_bool(sage::kQkInt8Constant, false);
          _fn_attn_main_bq128 = _lib_attn_nax.function(
              "attn_steel_nax_h_bd128_bq128_bf16", fc128);
          _attn_bq128_seq = _fn_attn_main_bq128.valid() ? seq : -1;
        }
      } else {
        _fn_attn_main_bq128 = metal_compute::ComputeFunction{};
        _attn_bq128_seq = -1;
      }
      _fn_attn_main_i8 = sage_on ? build(seq, false, true, vm_i8 != 0)
                                 : metal_compute::ComputeFunction{};
      // The int8 P*V's band (see _fn_attn_main_i8_qk): the prefix rows'
      // own function, and the video rows' params from their first block.
      _fn_attn_main_i8_qk = metal_compute::ComputeFunction{};
      _attn_band_nb = 0;
      const bool band_on = !c.sage.pv8_all_rows;
      const int nb = (L.video_start + A_BQ - 1) / A_BQ;
      if (sage_on && pv8_on && band_on && nb > 0 &&
          nb < (seq + A_BQ - 1) / A_BQ) {
        metal_compute::FunctionConstants fq;
        fq.set_bool(200, (seq % A_BQ) == 0).set_bool(201, (seq % A_BK) == 0)
            .set_bool(300, false).set_bool(301, false).set_bool(302, false)
            .set_bool(303, vm_i8 != 0).set_bool(312, vm_i8 != 0)
            .set_bool(313, vm_i8 == 2)
            .set_bool(sage::kQkInt8Constant, true);
        MetalSageAttention::pv8_constants(fq, false);
        fq.set_bool(sage::kQTokenScaleConstant, true);
        _fn_attn_main_i8_qk = _lib_attn_nax.function(
            "attn_steel_nax_h_bd128_bf16", fq);
        if (_attn_p_band.empty()) {
          _attn_p_band = _mc->make_shared_buffer(sizeof(P));
        }
        if (_fn_attn_main_i8_qk.valid() && !_attn_p_band.empty()) {
          std::memcpy(_attn_p_band.contents(), _attn_p_main.contents(),
                      sizeof(P));
          static_cast<P*>(_attn_p_band.contents())->NQ_aligned -= nb;
          _attn_band_nb = nb;
        }
      }
      // The same fallback as at load, for a sequence the matrix-core entry
      // refused: said once, so a Sage run that went dense is not reported
      // as a Sage run.
      if (sage_want && !_fn_attn_main_i8.valid() && !_sage_off_noted &&
          _mc->session() != nullptr) {
        _sage_off_noted = true;
        _mc->session()->log_normal(fmt(
            "MetalMiniMaxH3Transformer: sage_attn is off at {} rows -- the "
            "matrix-core flash entry does not build for this sequence, so "
            "attention runs the dense kernel", seq));
      }
      _attn_seq = seq;
      _attn_text = n_text;
      _attn_nax_built = _attn_nax ? 1 : 0;
      _attn_sage_built = sage_on ? 1 : 0;
      _attn_pv8_built = pv8_on ? 1 : 0;
      _attn_wide_built = wide_tile ? 1 : 0;
      _attn_vm_i8_built = vm_i8;
    }
  }
  // THE BANDED ATTENTION: a band's queries -- head-major in the whole-
  // sequence window, from the band's first row -- over every row's keys,
  // its output row-major into the band's own buffer. The dense kernel and
  // the dense parameters but for qL and the strides, so a query row's
  // arithmetic is the whole sequence's. One block per band size (full,
  // last). Under Sage's int8 P*V the prompt's, conditioning's and
  // soundtrack's query blocks -- [0, band_nb), counted over the sequence
  // -- keep the int8 QK alone, as the whole sequence's do: a band of them
  // whole on variant 2, and the band their last block lies in split
  // there, its video blocks on params of their own (`_attn_p_bandq_rest`:
  // qL kept, NQ_aligned short of the band's leading blocks, as
  // `_attn_p_band` is the whole sequence's). They pass band 0 wherever
  // the references do -- a Ref2VA clip's rows, an in-context refine's
  // draft (dozens of bands at 2K) -- and a band of them on the P*V is
  // not the whole sequence's arithmetic. None where the sequence has no
  // video rows past them, as the whole sequence's rule has it.
  // Pipelines per band size: dense, and under Sage its three variants.
  int band_nb = 0;
  if (band > 0 && sage_on && pv8_on && !c.sage.pv8_all_rows) {
    const int nb = (L.video_start + A_BQ - 1) / A_BQ;
    if (nb > 0 && nb < (seq + A_BQ - 1) / A_BQ) { band_nb = nb; }
  }
  if (band > 0 && (_attn_bandq_seq != seq || _attn_bandq_rows != band ||
                   _attn_bandq_nax != (_attn_nax ? 1 : 0) ||
                   _attn_bandq_sage != (sage_on ? 1 : 0) ||
                   _attn_bandq_nb != band_nb ||
                   _attn_bandq_vm != (vmask_on ? (vm_pins ? 2 : 1) : 0))) {
    struct P {
      int B, H, D, qL, kL, gqa_factor;
      float scale;
      int NQ, NK, NQ_aligned, NK_aligned, qL_rem, kL_rem, qL_off;
      std::int64_t Q_strides[3], K_strides[3], V_strides[3], O_strides[3];
    };
    auto fill = [&](SharedBuffer& pb, int qL) {
      if (pb.empty()) { pb = _mc->make_shared_buffer(sizeof(P)); }
      if (pb.empty()) { return; }
      auto* p = static_cast<P*>(pb.contents());
      p->B = 1; p->H = NH; p->D = HD;
      p->qL = qL; p->kL = seq;
      p->gqa_factor = 1; p->scale = scale;
      p->NQ = (qL + A_BQ - 1) / A_BQ;
      p->NK = (seq + A_BK - 1) / A_BK;
      p->NQ_aligned = qL / A_BQ; p->NK_aligned = seq / A_BK;
      p->qL_rem = qL - p->NQ_aligned * A_BQ;
      p->kL_rem = seq - p->NK_aligned * A_BK;
      p->qL_off = 0;
      const std::int64_t hm[3] = {(std::int64_t)NH * seq * HD,
                                  (std::int64_t)seq * HD, HD};
      for (int i = 0; i < 3; ++i) {
        p->Q_strides[i] = hm[i];
        p->K_strides[i] = hm[i];
        p->V_strides[i] = hm[i];
      }
      p->O_strides[0] = (std::int64_t)qL * I;
      p->O_strides[1] = HD;
      p->O_strides[2] = I;
    };
    auto build = [&](int qL, int variant) {
      metal_compute::FunctionConstants fc;
      fc.set_bool(200, (qL % A_BQ) == 0).set_bool(201, (seq % A_BK) == 0)
          .set_bool(300, false).set_bool(301, false).set_bool(302, false)
          .set_bool(303, vmask_on).set_bool(312, vmask_on)
          .set_bool(313, vm_pins)
          .set_bool(sage::kQkInt8Constant, variant >= 1);
      MetalSageAttention::pv8_constants(fc, variant == 3);
      if (variant == 2) { fc.set_bool(sage::kQTokenScaleConstant, true); }
      return _attn_nax
                 ? _lib_attn_nax.function("attn_steel_nax_h_bd128_bf16", fc)
                 : _lib_attn.function("attn_steel_h_bd128_bf16", fc);
    };
    for (int k = 0; k < 2; ++k) {
      const int qL = k == 0 ? band : seq % band;
      for (int v = 0; v < 4; ++v) {
        _fn_attn_bandv[k][v] = metal_compute::ComputeFunction{};
      }
      if (qL == 0) { continue; }
      fill(k == 0 ? _attn_p_bandq : _attn_p_bandq_tail, qL);
      _fn_attn_bandv[k][0] = build(qL, 0);
      if (sage_on) {
        for (int v = 1; v < 4; ++v) { _fn_attn_bandv[k][v] = build(qL, v); }
      }
    }
    // The band the prefix's last block lies in, split at it: its rows
    // (a full band's, or the last's) and its leading prefix blocks. A
    // prefix that ends on a band's edge splits none. Bands start on whole
    // query tiles (band_rows: multiples of 128).
    const int per = band / A_BQ;
    const int pk = per > 0 ? band_nb / per : 0;
    const int pre = per > 0 ? band_nb % per : 0;
    if (band_nb > 0 && pre > 0) {
      fill(_attn_p_bandq_rest, std::min(band, seq - pk * band));
      if (!_attn_p_bandq_rest.empty()) {
        static_cast<P*>(_attn_p_bandq_rest.contents())->NQ_aligned -= pre;
      }
    }
    _attn_bandq_seq = seq;
    _attn_bandq_rows = band;
    _attn_bandq_nax = _attn_nax ? 1 : 0;
    _attn_bandq_sage = sage_on ? 1 : 0;
    _attn_bandq_nb = band_nb;
    _attn_bandq_vm = vmask_on ? (vm_pins ? 2 : 1) : 0;
  }
  if (band > 0 &&
      (!_fn_attn_bandv[0][0].valid() ||
       (seq % band != 0 && !_fn_attn_bandv[1][0].valid()))) {
    return fail("banded attention: the steel pipelines did not build");
  }
  // THE TEXT REFINER'S BANDS (text_band_rows): a band of the prompt's
  // queries, head-major in the windows at the prompt's own length, over
  // every prompt key, its output row-major into the band's buffer. The
  // whole refiner's dense kernel and parameters but for qL and the
  // strides -- the main bands' rule -- so a prompt row's arithmetic is
  // the whole refiner's.
  if (tband > 0 && (_attn_tband_text != n_text || _attn_tband_rows != tband ||
                    _attn_tband_nax != (_attn_nax ? 1 : 0))) {
    struct P {
      int B, H, D, qL, kL, gqa_factor;
      float scale;
      int NQ, NK, NQ_aligned, NK_aligned, qL_rem, kL_rem, qL_off;
      std::int64_t Q_strides[3], K_strides[3], V_strides[3], O_strides[3];
    };
    for (int k = 0; k < 2; ++k) {
      _fn_attn_tband[k] = metal_compute::ComputeFunction{};
      const int qL = k == 0 ? tband : n_text % tband;
      if (qL == 0) { continue; }
      SharedBuffer& pb = _attn_p_tband[k];
      if (pb.empty()) { pb = _mc->make_shared_buffer(sizeof(P)); }
      if (pb.empty()) { continue; }
      auto* p = static_cast<P*>(pb.contents());
      p->B = 1; p->H = NH; p->D = HD;
      p->qL = qL; p->kL = n_text;
      p->gqa_factor = 1; p->scale = scale;
      p->NQ = (qL + A_BQ - 1) / A_BQ;
      p->NK = (n_text + A_BK - 1) / A_BK;
      p->NQ_aligned = qL / A_BQ; p->NK_aligned = n_text / A_BK;
      p->qL_rem = qL - p->NQ_aligned * A_BQ;
      p->kL_rem = n_text - p->NK_aligned * A_BK;
      p->qL_off = 0;
      const std::int64_t hm[3] = {(std::int64_t)NH * n_text * HD,
                                  (std::int64_t)n_text * HD, HD};
      for (int i = 0; i < 3; ++i) {
        p->Q_strides[i] = hm[i];
        p->K_strides[i] = hm[i];
        p->V_strides[i] = hm[i];
      }
      p->O_strides[0] = (std::int64_t)qL * I;
      p->O_strides[1] = HD;
      p->O_strides[2] = I;
      metal_compute::FunctionConstants fc;
      fc.set_bool(200, (qL % A_BQ) == 0).set_bool(201, (n_text % A_BK) == 0)
          .set_bool(300, false).set_bool(301, false).set_bool(302, false)
          .set_bool(303, false)
          .set_bool(sage::kQkInt8Constant, false);
      MetalSageAttention::pv8_constants(fc, false);
      _fn_attn_tband[k] =
          _attn_nax
              ? _lib_attn_nax.function("attn_steel_nax_h_bd128_bf16", fc)
              : _lib_attn.function("attn_steel_h_bd128_bf16", fc);
    }
    _attn_tband_text = n_text;
    _attn_tband_rows = tband;
    _attn_tband_nax = _attn_nax ? 1 : 0;
  }
  if (tband > 0 &&
      (!_fn_attn_tband[0].valid() ||
       (n_text % tband != 0 && !_fn_attn_tband[1].valid()))) {
    return fail("banded text refiner: the steel pipelines did not build");
  }
  // Sol's last band on an object of its own (see _sol_tail).
  if (band > 0 && sol_on && seq % band != 0 && !_sol_tail) {
    std::string serr;
    _sol_tail = MetalSolAttention::load(_mc, /*bf16=*/true, &serr);
    if (!_sol_tail) {
      return fail("banded attention: Sol for the last band: " + serr);
    }
  }
  if (band > 0 && sol_on && _sol_tail) {
    _sol_tail->set_arena(_s.qkv, metal_compute::SharedBuffer{});
  }
  // The SAME entry point as the dense pair, specialised on has_spans --
  // so it is built here rather than in the block above, which only runs
  // when that pair is dirty. Its tag is the sequence length AND the
  // kernel, because the tiles differ between the two.
  //
  // The matrix-core spelling was resolved before the tiles were chosen
  // (it is what chooses them); this is the ALU one, which is what an M4
  // runs and what VPIPE_H3_NO_ATTN_NAX asks for.
  if (steel_spans && !_attn_nax
      && (_attn_spans_seq != seq || _attn_spans_nax != 0)) {
    metal_compute::FunctionConstants fc;
    fc.set_bool(200, (seq % A_BQ) == 0).set_bool(201, (seq % A_BK) == 0)
        .set_bool(300, false).set_bool(301, false).set_bool(302, false)
        .set_bool(303, true);
    _fn_attn_spans = _lib_attn.function("attn_steel_h_bd128_bf16", fc);
    _attn_spans_seq = seq;
    _attn_spans_nax = 0;
  }
  if (use_steel) {
    use_steel = _fn_attn_main.valid() && _fn_attn_text.valid();
  }
  // ---- the streaming split: two parameter blocks, two pipelines ------
  //
  // Filled per forward: the cache's row count moves with every commit,
  // and with it kL. Both attentions are the same steel entry the dense
  // path runs -- only the strides differ: queries and outputs are rows of
  // the head-major [NH, seq, HD] scratch, keys and values rows of the
  // [NH, cache + seq, HD] staging the cache gathers into.
  const int s_rows = sattn ? skv->rows() : 0;
  const int s_media = seq - n_text;
  const metal_compute::ComputeFunction* s_fn_text = nullptr;
  const metal_compute::ComputeFunction* s_fn_media = nullptr;
  if (sattn) {
    if (!use_steel) {
      return fail("streaming attention: the steel flash kernel is "
                  "unavailable");
    }
    struct P {
      int B, H, D, qL, kL, gqa_factor;
      float scale;
      int NQ, NK, NQ_aligned, NK_aligned, qL_rem, kL_rem, qL_off;
      std::int64_t Q_strides[3], K_strides[3], V_strides[3], O_strides[3];
    };
    for (SharedBuffer* pb : {&_sattn_p_text, &_sattn_p_media}) {
      if (pb->empty()) { *pb = _mc->make_shared_buffer(sizeof(P)); }
      if (pb->empty()) { return fail("streaming attention: params"); }
    }
    const int SR = s_rows + seq;
    auto fill = [&](SharedBuffer& pb, int qL, int kL) {
      auto* p = static_cast<P*>(pb.contents());
      p->B = 1; p->H = NH; p->D = HD;
      p->qL = qL; p->kL = kL;
      p->gqa_factor = 1; p->scale = scale;
      p->NQ = (qL + A_BQ - 1) / A_BQ;
      p->NK = (kL + A_BK - 1) / A_BK;
      p->NQ_aligned = qL / A_BQ; p->NK_aligned = kL / A_BK;
      p->qL_rem = qL - p->NQ_aligned * A_BQ;
      p->kL_rem = kL - p->NK_aligned * A_BK;
      p->qL_off = 0;
      const std::int64_t q[3] = {(std::int64_t)NH * seq * HD,
                                 (std::int64_t)seq * HD, HD};
      const std::int64_t k[3] = {(std::int64_t)NH * SR * HD,
                                 (std::int64_t)SR * HD, HD};
      for (int i = 0; i < 3; ++i) {
        p->Q_strides[i] = q[i];
        p->O_strides[i] = q[i];
        p->K_strides[i] = k[i];
        p->V_strides[i] = k[i];
      }
    };
    fill(_sattn_p_text, n_text, n_text);
    fill(_sattn_p_media, s_media, SR);
    auto pipeline = [&](int qL, int kL) -> metal_compute::ComputeFunction* {
      const int nx = _attn_nax ? 1 : 0;
      const int aq = (qL % A_BQ) == 0 ? 1 : 0;
      const int ak = (kL % A_BK) == 0 ? 1 : 0;
      metal_compute::ComputeFunction& f = _fn_sattn[nx][aq][ak];
      if (!f.valid()) {
        metal_compute::FunctionConstants fc;
        fc.set_bool(200, aq != 0).set_bool(201, ak != 0)
            .set_bool(300, false).set_bool(301, false).set_bool(302, false)
            .set_bool(303, false)
            .set_bool(sage::kQkInt8Constant, false);
        f = _attn_nax
                ? _lib_attn_nax.function("attn_steel_nax_h_bd128_bf16", fc)
                : _lib_attn.function("attn_steel_h_bd128_bf16", fc);
      }
      return &f;
    };
    s_fn_text = pipeline(n_text, n_text);
    s_fn_media = pipeline(s_media, SR);
    if (!s_fn_text->valid() || !s_fn_media->valid()) {
      return fail("streaming attention: the steel pipelines did not build");
    }
  }
  // A block-sparse kernel that did not validate must not fall back to
  // the DENSE one: dense attention over a windowed model is not a
  // slower answer, it is a different one, and the linear branch beside
  // it would then double count. Fall to sdpa_spans_f16 instead, which
  // is the same mask by another route.
  const bool spans_ok = steel_spans && _fn_attn_spans.valid();
  if (vdn_linear && !spans_ok) { use_steel = false; }
  // The scalar fallback has no strides, so a build that fails to make
  // the steel functions falls all the way back -- head-major buffers,
  // transposes and all. That is why the arena still carries them.
  const int  fused     = use_steel ? fused_attn : 0;
  const bool fused_qkv = (fused & kFusedAttnQkv) != 0;
  const bool fused_out = (fused & kFusedAttnOut) != 0;

  // ---- env-gated per-section GPU timing (VPIPE_H3_DIT_PROFILE) --------
  // The whole forward is ONE deferred stream, so there is nothing to
  // time inside it without splitting: each psplit() ends the encoder,
  // commits, waits and charges the slice to a bucket. That serializes
  // the GPU and inflates the total, so read the SHARE, not the sum.
  const bool prof = std::getenv("VPIPE_H3_DIT_PROFILE") != nullptr;
  double t_in = 0, t_adaln = 0, t_qkv = 0, t_prep = 0, t_attn = 0,
         t_oproj = 0, t_ff = 0, t_elt = 0, t_final = 0, t_vdn = 0, t_vdn_read = 0, t_sgate = 0;
  // A failure INSIDE the block lambda, which returns void. Checked after
  // every call: a branch that could not encode has left a partial run of
  // dispatches, and running the stack on top of it would produce a
  // plausible video with one block's attention missing.
  std::string vdn_err;
  std::string sol_err;
  // A rank of a split DiT (Config::tp): the link to the others failed.
  std::string tp_err;

  // ---- env-gated streaming split (VPIPE_H3_STREAM_PROFILE) ------------
  // How much of a streamed block's wall time is the DISK read and how
  // much is the GPU. Unlike the section profile above this adds NO
  // barriers: the streamed path already loads serially and already
  // commits-and-waits per block (it must, before the weights go away),
  // so both ends are on the critical path whether or not we time them.
  //
  // It answers one question -- what a weight PREFETCH could hide. The
  // read is hideable under the GPU only up to min(read, gpu), so the
  // ceiling on prefetch is read/(read+gpu) and there is no point
  // building it until that number is worth having. Both terms move with
  // the machine: block bytes with the quantization, read rate with the
  // storage (internal NVMe, Thunderbolt, USB), gpu with the geometry.
  const bool sprof = std::getenv("VPIPE_H3_STREAM_PROFILE") != nullptr;
  double sp_read_ms = 0, sp_gpu_ms = 0;
  std::size_t sp_read_bytes = 0;
  int sp_blocks = 0;
  // The host's share of a streamed block, which the GPU waits out: the
  // block's encode (adapter factors read back included, `fill` apart),
  // and a promotion's copy out of the slot, keep pass, adapter factors
  // and wiring.
  double sp_enc_ms = 0, sp_fill_ms = 0;
  double sp_clone_ms = 0, sp_keep_ms = 0, sp_klora_ms = 0, sp_wire_ms = 0;
  int sp_promoted = 0;
  auto sp_ms = [](std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
  };
  const double sp_alloc0 = sprof && _ws ? _ws->stats().streamed_alloc_ms : 0.0;
  const double sp_fetch0 = sprof && _ws ? _ws->stats().streamed_fetch_ms : 0.0;
  const auto t_begin = std::chrono::steady_clock::now();
  std::chrono::steady_clock::time_point mark = t_begin;

  if (!_prologue_logged && _mc->session() != nullptr) {
    _prologue_logged = true;
    const auto p_end = PClock::now();
    _mc->session()->log_normal(fmt(
        "[h3-dit] first forward at {} rows: {:.0f} ms before block 0 "
        "(scratch {:.0f}, residency+wire {:.0f}, gemm autotune {:.0f}, "
        "rope/temb/attn setup {:.0f})", seq, p_ms(p_t0, p_end),
        p_ms(p_t0, p_scratch), p_ms(p_scratch, p_resid),
        p_ms(p_resid, p_tune), p_ms(p_tune, p_end)));
  }

  // A TRAINING RANK MEETS ITS PEER HERE, ON THE CPU (set_tp_meet), its
  // forward's tuning and setup done and nothing yet encoded: a rank that
  // tuned a new length longer -- 0.2-1.6 s, the two GPUs' times apart --
  // or paged its blocks in is waited out by the other's CPU, not by its
  // GPU parked on a band's sum, which the watchdog counts. Every rank
  // runs the same forwards, so the meetings pair; the rows are compared.
  if (_tp_meet && _tp_pipe != nullptr) {
    const std::int64_t mine = seq;
    std::int64_t other = -1;
    std::string e;
    if (!tp_bulk(&mine, &other, sizeof mine, TpDType::kF32, &e)) {
      return fail("before the blocks: " + e);
    }
    if (other != mine) {
      return fail(fmt("tensor parallel: this rank's forward is {} rows, "
                      "the other's {}", mine, other)());
    }
  }
  // perf-flops: what an aborted forward added and never flushed is
  // dropped.
  _flops.begin();
  CommandStream stream = _mc->make_command_stream();
  // A SPLIT FORWARD THAT DOES NOT REACH ITS END -- a stop, a block's
  // read or adapter failing, a fault in a streamed block's buffer, Sol
  // or VDN refusing -- ends its generation, here, before the stream goes
  // (declared after it): its peer may have gone on to another block, so
  // no later forward of this generation can be in step with it; and an
  // exchange left posted would hold the worker. With every sum awaited
  // on the CPU nothing is posted between blocks, so "did not finish",
  // not pending(), is the test. A forward that ran to its end has
  // nothing pending.
  struct TpEnd {
    TpOverlap* pipe;
    bool finished = false;
    const char* why = "the forward ended early";
    ~TpEnd()
    {
      if (pipe != nullptr && (!finished || pipe->pending())) {
        pipe->abandon(why);
      }
    }
  } tp_end{_tp_pipe.get()};
  {
    ComputeEncoder enc = stream.begin_compute();
    // TRAINING: `n` elements of `src` from element `so` into `dst` from
    // element `doff` -- a tap's copy (Step::train). The destination at a
    // byte offset: a checkpoint arena is n_layers slices and passes 2^31
    // elements.
    const TrainTap* const tap = in.train;
    auto tap_copy = [&](const SharedBuffer& src, std::size_t so,
                        const SharedBuffer* dst, std::size_t doff,
                        std::size_t n) {
      if (dst == nullptr || dst->empty() || n == 0) { return; }
      enc.set_function(_fn_copy);
      enc.set_buffer(0, src, so * 2);
      enc.set_buffer(1, *dst, doff * 2);
      enc.set_constant(2, 0);
      enc.set_constant(3, (int)n);
      enc.dispatch({(unsigned)n, 1, 1}, {256, 1, 1});
    };
    auto psplit = [&](double& acc) {
      if (!prof) { return; }
      enc.end();
      _flops.flush(stream);
      stream.commit().wait();
      acc += std::chrono::duration<double, std::milli>(
                 std::chrono::steady_clock::now() - mark).count();
      // The same stream: a fresh one is a new queue, and its first
      // commit costs ~1-1.9 ms against ~0.25 reused (gemm_i8.a_fresh_
      // stream_per_commit_costs).
      enc = stream.begin_compute();
      mark = std::chrono::steady_clock::now();
    };
    // Per-modality row RMS of the packed activation, read back mid-stream.
    // The three modalities occupy disjoint row ranges, so this says
    // whether the text rows carry signal at all and whether the media
    // rows respond to them. Costs a full GPU drain, so it is opt-in.
    const bool xprobe = std::getenv("VPIPE_H3_XPROBE") != nullptr;
    auto xdump = [&](const char* where) {
      if (!xprobe) { return; }
      enc.end();
      _flops.flush(stream);
      stream.commit().wait();
      const auto* p = static_cast<const std::uint16_t*>(s.x.contents());
      auto band = [&](int r0, int n) {
        double a = 0.0;
        for (int r = 0; r < n; ++r) {
          for (int k = 0; k < H; ++k) {
            const std::uint32_t u =
                (std::uint32_t)p[(std::size_t)(r0 + r) * H + k] << 16;
            float v;
            std::memcpy(&v, &u, 4);
            a += (double)v * v;
          }
        }
        return n > 0 ? std::sqrt(a / ((double)n * H)) : 0.0;
      };
      if (_mc->session() != nullptr) {
        _mc->session()->info(fmt(
            "h3-xprobe {:22s} text[0,{}) {:.5f}  audio[{},+{}) {:.5f}  "
            "video[{},+{}) {:.5f}", where, n_text, band(0, n_text),
            L.audio_start, n_audio, band(L.audio_start, n_audio),
            L.video_start, L.num_video_rows,
            band(L.video_start, L.num_video_rows)));
      }
      // The same stream: a fresh one is a new queue, and its first
      // commit costs ~1-1.9 ms against ~0.25 reused (gemm_i8.a_fresh_
      // stream_per_commit_costs).
      enc = stream.begin_compute();
      mark = std::chrono::steady_clock::now();
    };
    // The same read-back over an ARBITRARY intermediate, so one block's
    // internals can be walked GEMM by GEMM. `bprobe` is set only for the
    // block being dissected -- every call drains the GPU.
    bool bprobe = false;
    // Which block the tripwire tags its findings with. Set in the loop
    // for the same reason bprobe is: the block lambda is defined before
    // the loop variable exists.
    int trip_blk = -1;
    auto bdump = [&](const char* where, const SharedBuffer& buf, int width) {
      if (!bprobe || _mc->session() == nullptr) { return; }
      enc.end();
      _flops.flush(stream);
      stream.commit().wait();
      const auto* p = static_cast<const std::uint16_t*>(buf.contents());
      auto band = [&](int r0, int n) {
        double a = 0.0;
        for (int r = 0; r < n; ++r) {
          for (int k = 0; k < width; ++k) {
            const std::uint32_t u =
                (std::uint32_t)p[(std::size_t)(r0 + r) * width + k] << 16;
            float v;
            std::memcpy(&v, &u, 4);
            a += (double)v * v;
          }
        }
        return n > 0 ? std::sqrt(a / ((double)n * width)) : 0.0;
      };
      _mc->session()->info(fmt(
          "h3-bprobe {:14s} w{:5}  text {:12.5f}  audio {:12.5f}  "
          "video {:12.5f}", where, width, band(0, n_text),
          band(L.audio_start, n_audio),
          band(L.video_start, L.num_video_rows)));
      // The same stream: a fresh one is a new queue, and its first
      // commit costs ~1-1.9 ms against ~0.25 reused (gemm_i8.a_fresh_
      // stream_per_commit_costs).
      enc = stream.begin_compute();
      mark = std::chrono::steady_clock::now();
    };
    // THE FEED-FORWARD INPUT, SAVED: with VPIPE_H3_FF_CAPTURE=<dir>, each
    // main block's [rows, H] fc1 input -- norm 2 and the modulation
    // applied -- goes to <dir>/ff_in_<block>.bf16 as raw bf16, once (a
    // file already there is kept, so the first forward's stays). Real
    // activations for the ANE tier's numerics studies; it drains the GPU
    // at every block, so it is a diagnostic only.
    static const char* const kffcap = std::getenv("VPIPE_H3_FF_CAPTURE");
    auto bsave = [&](const SharedBuffer& buf, int nrows, int width) {
      if (kffcap == nullptr || *kffcap == '\0' || trip_blk < 0) { return; }
      const std::string path = std::string(kffcap) + "/ff_in_" +
                               std::to_string(trip_blk) + ".bf16";
      if (FILE* f = std::fopen(path.c_str(), "rb")) {
        std::fclose(f);
        return;
      }
      enc.end();
      _flops.flush(stream);
      stream.commit().wait();
      if (FILE* f = std::fopen(path.c_str(), "wb")) {
        std::fwrite(buf.contents(), 2, (std::size_t)nrows * width, f);
        std::fclose(f);
      }
      enc = stream.begin_compute();
      mark = std::chrono::steady_clock::now();
    };
    // THE TRIPWIRE. One dispatch per checked tensor, no drain, so it can
    // run on EVERY op of EVERY block without changing the timing that
    // this bug turned out to depend on. `tag` is block * 16 + op, and the
    // report is read once after the forward commits.
    static const bool ktrip =
        std::getenv("VPIPE_H3_NAN_TRIP") != nullptr;
    if (ktrip && !_nan_report.empty()) {
      std::memset(_nan_report.contents(), 0, 1024 * sizeof(unsigned));
    }
    auto trip = [&](int blk, int op, const SharedBuffer& b,
                    std::size_t n) {
      if (!ktrip || !_fn_nan_trip.valid() || _nan_report.empty() ||
          b.empty() || n == 0) {
        return;
      }
      enc.set_function(_fn_nan_trip);
      enc.set_buffer(0, b);
      enc.set_buffer(1, _nan_report);
      enc.set_constant(2, (unsigned)n);
      enc.set_constant(3, (unsigned)(blk * 16 + op));
      enc.dispatch({(unsigned)n, 1, 1}, {256, 1, 1});
    };

    auto rms = [&](const SharedBuffer& x, std::size_t x_off,
                   const SharedBuffer& g, const SharedBuffer& y,
                   std::size_t y_off, int rows, int width, float eps) {
      enc.set_function(_fn_rms);
      enc.set_buffer(0, x, x_off * 2);
      enc.set_buffer(1, g);
      enc.set_buffer(2, y, y_off * 2);
      enc.set_constant(3, width);
      enc.set_constant(4, eps);
      enc.dispatch({256, (unsigned)rows, 1}, {256, 1, 1});
    };
    // Where this block reads its modulation from. Unbaked that is always
    // the s.mod scratch the AdaLN GEMM just wrote; baked it is a SLICE of
    // the block's table, bound at an offset so nothing is copied. The
    // block lambda sets both before using them.
    const SharedBuffer* mod_buf = &s.mod;
    std::size_t mod_off = 0;
    // A THREAD-AN-ELEMENT PASS GOES IN ROW BANDS of elt_rows(width): its
    // kernel counts the elements in an int, and the whole-sequence block
    // runs these over every row at once (the banded block's rows are a
    // band's). Every row's arithmetic is the one-grid pass's.
    const int elt_h = elt_rows(H);
    const int elt_ff = elt_rows(FF);
    auto modulate = [&](const SharedBuffer& x, const SharedBuffer& mod,
                        std::size_t mod_byte_off,
                        const SharedBuffer& idx, const SharedBuffer& y,
                        int rows, int stride, int scale_off, int shift_off) {
      enc.set_function(_fn_modulate);
      enc.set_buffer(1, mod, mod_byte_off);
      enc.set_constant(4, H);
      enc.set_constant(5, stride);
      enc.set_constant(6, scale_off);
      enc.set_constant(7, shift_off);
      for (int r0 = 0; r0 < rows; r0 += elt_h) {
        const int n = std::min(elt_h, rows - r0);
        const std::size_t eo = (std::size_t)r0 * H * 2;
        enc.set_buffer(0, x, eo);
        enc.set_buffer(2, idx, (std::size_t)r0 * 4);
        enc.set_buffer(3, y, eo);
        enc.set_constant(8, n * H);
        enc.dispatch({(unsigned)(n * H), 1, 1}, {256, 1, 1});
      }
    };
    auto gated = [&](const SharedBuffer& x, const SharedBuffer& sub, int rows,
                     int gate_off) {
      enc.set_function(_fn_gated);
      enc.set_buffer(1, *mod_buf, mod_off * 2);
      enc.set_constant(4, H);
      enc.set_constant(5, 6 * H);
      enc.set_constant(6, gate_off);
      for (int r0 = 0; r0 < rows; r0 += elt_h) {
        const int n = std::min(elt_h, rows - r0);
        const std::size_t eo = (std::size_t)r0 * H * 2;
        enc.set_buffer(0, x, eo);
        enc.set_buffer(2, s.adaln_idx, (std::size_t)r0 * 4);
        enc.set_buffer(3, sub, eo);
        enc.set_constant(7, n * H);
        enc.dispatch({(unsigned)(n * H), 1, 1}, {256, 1, 1});
      }
    };
    // `r0`: x's first row (the text refiner's bands).
    auto residual = [&](const SharedBuffer& x, const SharedBuffer& sub,
                        int rows, int r0 = 0) {
      enc.set_function(_fn_residual);
      for (int e0 = 0; e0 < rows; e0 += elt_h) {
        const int n = std::min(elt_h, rows - e0);
        const std::size_t xo = (std::size_t)(r0 + e0) * H * 2;
        enc.set_buffer(0, x, xo);
        enc.set_buffer(1, sub, (std::size_t)e0 * H * 2);
        enc.set_buffer(2, x, xo);
        enc.set_constant(3, n * H);
        enc.dispatch({(unsigned)(n * H), 1, 1}, {256, 1, 1});
      }
    };
    // q, k and v all come straight out of the ONE fused [rows, 3*I]
    // projection. `rot` 0 makes this a pure strided transpose, which is
    // what V needs and what the refiner needs for all three.
    auto trope = [&](const SharedBuffer& dst, int rows, int off, int rot) {
      enc.set_function(_fn_trope);
      enc.set_buffer(0, s.qkv); enc.set_buffer(1, dst);
      enc.set_buffer(2, s.rcos); enc.set_buffer(3, s.rsin);
      enc.set_constant(4, NH);
      enc.set_constant(5, rows);
      enc.set_constant(6, HD);
      enc.set_constant(7, rot);
      enc.set_constant(8, 3 * I);
      enc.set_constant(9, off);
      enc.set_constant(10, QKV_HSTRIDE);   // grouping, see below
      enc.dispatch({(unsigned)HD, (unsigned)rows, (unsigned)NH},
                   {(unsigned)HD, 1, 1});
    };
    // The fused path's rope: the same rotation, written back over the
    // values it read. No transpose, and V -- which does not rotate --
    // needs no pass at all.
    auto rope_ip = [&](int rows, int off, int rot) {
      if (rot == 0) { return; }
      enc.set_function(_fn_rope_ip);
      enc.set_buffer(0, s.qkv);
      enc.set_buffer(1, s.rcos); enc.set_buffer(2, s.rsin);
      enc.set_constant(3, NH);
      enc.set_constant(4, rows);
      enc.set_constant(5, HD);
      enc.set_constant(6, rot);
      enc.set_constant(7, 3 * I);
      enc.set_constant(8, off);
      enc.set_constant(9, QKV_HSTRIDE);
      enc.dispatch({(unsigned)HD, (unsigned)rows, (unsigned)NH},
                   {(unsigned)HD, 1, 1});
    };
    auto qk_norm = [&](const SharedBuffer& g, int rows, int off) {
      enc.set_function(_fn_rms_heads);
      enc.set_buffer(0, s.qkv); enc.set_buffer(1, g);
      enc.set_constant(2, rows);
      enc.set_constant(3, NH);
      enc.set_constant(4, HD);
      enc.set_constant(5, 3 * I);
      enc.set_constant(6, off);
      enc.set_constant(7, c.qk_norm_eps);
      enc.set_constant(8, QKV_HSTRIDE);    // grouping, see below
      enc.dispatch({32, (unsigned)(rows * NH), 1}, {32, 1, 1});
    };
    // `layer` is the block index, because Sol leaves the leading
    // `dense_layers` alone: the first blocks are where the residual
    // stream is least redundant, and the published profile keeps one of
    // 48 exact for that reason.
    // A CONTROLNET's block is being encoded (attach_control): a main
    // block's arithmetic over the control stream, with the reference's
    // dense attention -- no streaming attention, Sol, Sage, VDN or wide
    // tile, no adapter, no ANE, no qkv staged ahead. Set around each
    // control block in the stack below.
    bool ctl_mode = false;
    auto attn = [&](int rows, bool main, int layer) {
      // perf-flops: every arm below counts the (query, key) pairs it
      // attends -- the window's share of them on the windowed arms.
      const long long dense = (long long)rows * rows;
      auto windowed = [&]() {
        const std::size_t sp = vmask_on ? _vm_kb_sparse : _vdn_kb_sparse;
        const std::size_t dn = vmask_on ? _vm_kb_dense : _vdn_kb_dense;
        return dn > 0 ? (long long)((double)dense * (double)sp / (double)dn)
                      : dense;
      };
      // TaoMate-H3's split, on the main blocks. The refiner below is text
      // alone either way.
      if (sattn && main && !ctl_mode) {
        // Text over the text, the media over the cache and the whole
        // sequence.
        _flops.attention(NH,
                         (long long)n_text * n_text +
                             (long long)s_media * (s_rows + seq),
                         HD);
        skv->encode_gather(enc, layer, s.kh, s.vh, rows);
        const std::size_t kv_text = (std::size_t)s_rows * HD * 2;
        const std::size_t q_media = (std::size_t)n_text * HD * 2;
        // Text rows over the text keys alone: staging rows past the cache.
        enc.set_function(*s_fn_text);
        enc.set_buffer(0, s.qh);
        enc.set_buffer(1, skv->staging_k(), kv_text);
        enc.set_buffer(2, skv->staging_v(), kv_text);
        enc.set_buffer(3, s.oh);
        enc.set_buffer(4, _sattn_p_text);
        enc.dispatch({32 * (unsigned)((n_text + A_BQ - 1) / A_BQ),
                      4 * (unsigned)NH, 1}, {32, 4, 1});
        // Media rows over [cache ; text ; media]: the whole staging.
        enc.set_function(*s_fn_media);
        enc.set_buffer(0, s.qh, q_media);
        enc.set_buffer(1, skv->staging_k());
        enc.set_buffer(2, skv->staging_v());
        enc.set_buffer(3, s.oh, q_media);
        enc.set_buffer(4, _sattn_p_media);
        enc.dispatch({32 * (unsigned)((s_media + A_BQ - 1) / A_BQ),
                      4 * (unsigned)NH, 1}, {32, 4, 1});
        // The commit reads the OLD cache out of staging, so it can only
        // come after both attentions have read it -- which the encoder's
        // order guarantees.
        if (stream_commit) {
          skv->encode_commit(enc, layer, splan, rows);
        }
        return;
      }
      // `main` only: the other two blocks are H3's TOKEN REFINER, which
      // attends over the prompt alone. There is no video sequence there
      // to be sparse in, and the published profile likewise leaves
      // everything but video self-attention dense.
      // SOL OR SPARK UNDER THE VIDEO ATTENTION MAP: a call a run of
      // frames over what the map lets it attend, the rows outside the
      // video on the masked kernel (encode_vm_sparse_).
      if (vm_sparse && main && !ctl_mode && layer >= vm_dense_layers) {
        VmSparseArgs va;
        va.q = &s.qh; va.k = &s.kh; va.v = &s.vh; va.out = &s.oh;
        va.seq = rows; va.video_start = L.video_start; va.tpf = vm_tpf;
        va.bq = A_BQ; va.bk = A_BK; va.scale = scale; va.spark = vm_spark;
        va.sage = sage_on && _sage && layer >= c.sage.dense_layers
                      ? _sage.get() : nullptr;
        va.sage_cfg = sage8;
        std::string serr;
        if (!encode_vm_sparse_(enc, va, &serr)) { sol_err = serr; }
        return;
      }
      // SPARK on the main blocks' video segment: everything else (prompt,
      // soundtrack, conditioning) exact keys and dense query rows.
      if (spark_on && main && !ctl_mode && layer >= c.spark.dense_layers) {
        // Sage on Spark's exact half, as on Sol's (the prologue runs
        // inside, over Spark's regrouped operands).
        _spark->set_sage(sage_on && _sage && layer >= c.sage.dense_layers
                             ? _sage.get() : nullptr,
                         sage8);
        std::string serr;
        if (!_spark->encode(enc, s.qh, s.kh, s.vh, s.oh, NH, rows, HD,
                            L.video_start, L.num_video_rows, scale,
                            _spark_fwd, &serr)) {
          sol_err = "spark_attn: " + serr;
        } else {
          spark_count_(NH, rows, L.num_video_rows, HD);
        }
        return;
      }
      if (sol_on && main && !ctl_mode && layer >= c.sol.dense_layers) {
        // The SINK is the layout's, not the config's: everything below
        // video_start is prompt and soundtrack, and those rows have to
        // be read exactly. Rounded outward to whole blocks inside the
        // kernel, so a ragged boundary keeps one extra block exact
        // rather than half a block approximate.
        sol::Config sc = _sol_fwd;
        sc.sink_start  = 0;
        sc.sink_tokens = main ? L.video_start : 0;
        std::string serr;
        // SAGE ON SOL'S EXACT HALF. The two are orthogonal -- Sol picks
        // which key blocks are attended, Sage how the ones that are get
        // multiplied -- and before this they simply did not meet: the
        // branch returns here, so a graph naming both ran Sage on the
        // ONE block Sol leaves dense and nothing said so.
        //
        // The prologue goes into the same encoder ahead of Sol's own
        // passes, over the head-major q/k Sol is about to read. Its
        // blocks are the EXACT half's, asked of Sol rather than assumed:
        // the scale arrays are one entry per that kernel's tiles.
        const bool sage_here =
            sage_on && _sage && layer >= c.sage.dense_layers &&
            _sol->uses_matrix_cores();
        bool sage_ok = false;
        if (sage_here) {
          const MetalSageAttention::Operand qo{&s.qh, 0, HD, rows * HD};
          const MetalSageAttention::Operand ko{&s.kh, 0, HD, rows * HD};
          const MetalSageAttention::Operand vo{&s.vh, 0, HD, rows * HD};
          std::string gerr;
          // MetalSolAttention::compose, not c.sage: the key smoothing
          // is exact under ONE softmax and Sol's row is split across
          // two, so composing has to quantize K raw. See that function.
          sage_ok = _sage->prepare(enc, qo, ko, NH, NH, rows, rows, HD,
                                   _sol->query_block(),
                                   _sol->key_block_unit(),
                                   MetalSolAttention::compose(sage8),
                                   &gerr, &vo);
          if (!sage_ok && sol_err.empty()) {
            sol_err = "sage_attn: " + gerr;
          }
        }
        _sol->set_sage(sage_ok ? _sage.get() : nullptr);
        if (!_sol->encode(enc, s.qh, s.kh, s.vh, s.oh, NH, rows, HD, scale,
                          sc, &serr)) {
          sol_err = "sol_attn: " + serr;
        } else {
          _flops.add(_sol_flops.routed(attention_flops(NH, dense, HD),
                                       _sol->total_blocks()));
        }
        return;
      }
      // The video token attention map, on the whole sequence: the same
      // block-sparse kernel, its per-element test the frame table -- under
      // Sage (int8 QK, and the int8 P*V on the video rows) on the whole
      // sequence's int8 pipelines, built masked for it (vm_i8).
      if (vmask_on && main && !ctl_mode) {
        bool i8_ok = false;
        if (sage_on && _fn_attn_main_i8.valid() && vm_i8 != 0 &&
            layer >= c.sage.dense_layers) {
          MetalSageAttention::Operand qo, ko, vo;
          if (fused_qkv) {
            qo = {&s.qkv, (std::size_t)Q_OFF, 3 * I, QKV_HSTRIDE};
            ko = {&s.qkv, (std::size_t)K_OFF, 3 * I, QKV_HSTRIDE};
            vo = {&s.qkv, (std::size_t)V_OFF, 3 * I, QKV_HSTRIDE};
          } else {
            qo = {&s.qh, 0, HD, rows * HD};
            ko = {&s.kh, 0, HD, rows * HD};
            vo = {&s.vh, 0, HD, rows * HD};
          }
          std::string gerr;
          i8_ok = _sage->prepare(enc, qo, ko, NH, NH, rows, rows, HD, A_BQ,
                                 A_BK, sage8, &gerr, &vo);
          if (i8_ok && pv8_on != _sage->pv8_ready()) {
            i8_ok = false;
            gerr = "the int8 P*V's operands were not made";
          }
          if (!i8_ok && sol_err.empty()) { sol_err = "sage_attn: " + gerr; }
        }
        if (i8_ok) {
          const int nq_all = (rows + A_BQ - 1) / A_BQ;
          const bool split = pv8_on && _attn_band_nb > 0 &&
                             _attn_band_nb < nq_all &&
                             _fn_attn_main_i8_qk.valid();
          if (fused_qkv) {
            enc.set_buffer(0, s.qkv, (std::size_t)Q_OFF * 2);
            enc.set_buffer(1, s.qkv, (std::size_t)K_OFF * 2);
            enc.set_buffer(2, s.qkv, (std::size_t)V_OFF * 2);
          } else {
            enc.set_buffer(0, s.qh); enc.set_buffer(1, s.kh);
            enc.set_buffer(2, s.vh);
          }
          enc.set_buffer(3, fused_out ? s.ob : s.oh);
          enc.set_buffer(4, _attn_p_main);
          _sage->bind(enc);
          bind_vm(enc, 0);
          if (!split) {
            enc.set_function(_fn_attn_main_i8);
            enc.dispatch({32 * (unsigned)nq_all, 4 * (unsigned)NH, 1},
                         {32, 4, 1});
            _flops.attention(NH, windowed(), HD);
            return;
          }
          // The prompt's, conditioning's and soundtrack's query blocks on
          // the int8 QK alone, the video's on the P*V from their first
          // block, as without the map.
          const int nb = _attn_band_nb;
          const std::size_t r0 = (std::size_t)nb * A_BQ;
          enc.set_function(_fn_attn_main_i8_qk);
          enc.dispatch({32u * (unsigned)nb, 4u * (unsigned)NH, 1},
                       {32, 4, 1});
          enc.set_function(_fn_attn_main_i8);
          const std::size_t qrow = fused_qkv ? (std::size_t)3 * I
                                             : (std::size_t)HD;
          const std::size_t orow = fused_out ? (std::size_t)I
                                             : (std::size_t)HD;
          if (fused_qkv) {
            enc.set_buffer(0, s.qkv, ((std::size_t)Q_OFF + r0 * qrow) * 2);
          } else {
            enc.set_buffer(0, s.qh, r0 * qrow * 2);
          }
          enc.set_buffer(3, fused_out ? s.ob : s.oh, r0 * orow * 2);
          enc.set_buffer(4, _attn_p_band);
          bind_vm(enc, (int)r0);
          if (!_sage->bind(enc, (int)r0)) {
            if (sol_err.empty()) {
              sol_err = "sage_attn: the video rows' operands did not bind";
            }
            return;
          }
          enc.dispatch({32u * (unsigned)(nq_all - nb), 4u * (unsigned)NH,
                        1}, {32, 4, 1});
          _flops.attention(NH, windowed(), HD);
          return;
        }
        enc.set_function(_fn_attn_vm);
        if (fused_qkv) {
          enc.set_buffer(0, s.qkv, (std::size_t)Q_OFF * 2);
          enc.set_buffer(1, s.qkv, (std::size_t)K_OFF * 2);
          enc.set_buffer(2, s.qkv, (std::size_t)V_OFF * 2);
        } else {
          enc.set_buffer(0, s.qh); enc.set_buffer(1, s.kh);
          enc.set_buffer(2, s.vh);
        }
        enc.set_buffer(3, fused_out ? s.ob : s.oh);
        enc.set_buffer(4, _attn_p_main);
        bind_vm(enc, 0);
        enc.dispatch({32 * (unsigned)((rows + A_BQ - 1) / A_BQ),
                      4 * (unsigned)NH, 1}, {32, 4, 1});
        _flops.attention(NH, windowed(), HD);
        return;
      }
      // The hybrid's softmax half: exact attention, but (video, video)
      // pairs restricted to the query frame's chunk window. Everything
      // touching a global row -- the prompt, the soundtrack -- stays
      // dense in both directions, which is what the spans' group 0 is.
      // The refiner blocks are not video and keep full attention.
      // The block-sparse steel kernel: the same MMA flash attention the
      // dense path runs, walking only the key blocks this query block's
      // window admits. `has_spans` is a function constant, so the dense
      // instantiations are unchanged -- the specialisation is resolved
      // before codegen.
      if (spans_ok && main && !ctl_mode) {
        enc.set_function(_fn_attn_spans);
        if (fused_qkv) {
          enc.set_buffer(0, s.qkv, (std::size_t)Q_OFF * 2);
          enc.set_buffer(1, s.qkv, (std::size_t)K_OFF * 2);
          enc.set_buffer(2, s.qkv, (std::size_t)V_OFF * 2);
        } else {
          enc.set_buffer(0, s.qh); enc.set_buffer(1, s.kh);
          enc.set_buffer(2, s.vh);
        }
        enc.set_buffer(3, fused_out ? s.ob : s.oh);
        enc.set_buffer(4, _attn_p_main);
        enc.set_buffer(8, _vdn_qb_off);
        enc.set_buffer(9, _vdn_qb_blocks);
        enc.set_buffer(10, _vdn_sp_params);
        enc.set_buffer(11, _vdn_sp_bounds);
        enc.dispatch({32 * (unsigned)((rows + A_BQ - 1) / A_BQ),
                      4 * (unsigned)NH, 1}, {32, 4, 1});
        _flops.attention(NH, windowed(), HD);
        return;
      }
      if (vdn_linear && main && !ctl_mode) {
        enc.set_function(_fn_sdpa_spans);
        enc.set_buffer(0, s.qh); enc.set_buffer(1, s.kh);
        enc.set_buffer(2, s.vh); enc.set_buffer(3, s.oh);
        enc.set_constant(4, scale); enc.set_constant(5, rows);
        enc.set_constant(6, HD); enc.set_constant(7, NH);
        enc.set_constant(8, NH); enc.set_constant(9, rows);
        enc.set_constant(10, rows);
        enc.set_buffer(11, _vdn_span_off);
        enc.set_buffer(12, _vdn_span_lo);
        enc.set_buffer(13, _vdn_span_hi);
        enc.set_constant(14, L.video_start);
        enc.set_constant(15, _vdn_tpf);
        enc.set_constant(16, _vdn_frames);
        enc.dispatch({32, (unsigned)NH, (unsigned)rows}, {32, 1, 1});
        _flops.attention(NH, windowed(), HD);
        return;
      }
      if (use_steel) {
        // SAGE: the int8 QK, on the MAIN blocks past `dense_layers`.
        //
        // Not the refiner's text attention -- that is a prompt, not a
        // video sequence, and it is short enough that the prologue would
        // cost more than the product it accelerates.
        //
        // The prologue goes into the SAME encoder, immediately before
        // the dispatch that reads it: the encoder orders them, so there
        // is no barrier to get wrong. It reads q and k exactly where the
        // attention will -- the fused projection in place, or the
        // head-major transposes -- so the two cannot disagree about
        // which head is which.
        const bool i8 = sage_on && main && !ctl_mode &&
                        _fn_attn_main_i8.valid() &&
                        layer >= c.sage.dense_layers;
        bool i8_ok = false;
        if (i8) {
          MetalSageAttention::Operand qo, ko, vo;
          if (fused_qkv) {
            qo = {&s.qkv, (std::size_t)Q_OFF, 3 * I, QKV_HSTRIDE};
            ko = {&s.qkv, (std::size_t)K_OFF, 3 * I, QKV_HSTRIDE};
            vo = {&s.qkv, (std::size_t)V_OFF, 3 * I, QKV_HSTRIDE};
          } else {
            qo = {&s.qh, 0, HD, rows * HD};
            ko = {&s.kh, 0, HD, rows * HD};
            vo = {&s.vh, 0, HD, rows * HD};
          }
          std::string gerr;
          // NH kv heads as well: H3 is MHA, gqa_factor 1.
          i8_ok = _sage->prepare(enc, qo, ko, NH, NH, rows, rows, HD, A_BQ,
                                 A_BK, sage8, &gerr, &vo);
          // The function was built with the int8 P*V's constants iff
          // pv8_on; a prologue that made no V would leave its buffers
          // unbound under them. Refused, never run so.
          if (i8_ok && pv8_on != _sage->pv8_ready()) {
            i8_ok = false;
            if (sol_err.empty()) {
              sol_err = "sage_attn: the int8 P*V's operands were not made";
            }
          }
          if (!i8_ok && sol_err.empty()) {
            sol_err = "sage_attn: " + gerr;
          }
        }
        // THE WIDE QUERY TILE, dense main path only: 8 simdgroups covering
        // 128 query rows per threadgroup, so the whole-K/V re-read happens
        // half as often. Its own pipeline and parameter block; everything
        // else (text rows, spans, Sage's int8 twin) stays at BQ 64.
        const bool wide_avail = wide_tile && main && !ctl_mode && !i8_ok &&
                                _attn_bq128_seq == rows &&
                                _fn_attn_main_bq128.valid() &&
                                !_attn_p_main_bq128.empty();
        // The probe runs HERE, one verdict per block, and the block's own
        // wall time comes back at the streamed commit below.
        // A control block (ctl_mode) runs the BQ 64 tile and is no
        // sample of the probe.
        const bool use_wide =
            !ctl_mode &&
            plan_attn_tile_(wide_avail, _stream_blocks) == 128;
        if (use_wide) {
          enc.set_function(_fn_attn_main_bq128);
        } else {
          enc.set_function(i8_ok ? _fn_attn_main_i8
                                 : (main ? _fn_attn_main : _fn_attn_text));
        }
        if (fused_qkv) {
          enc.set_buffer(0, s.qkv, (std::size_t)Q_OFF * 2);
          enc.set_buffer(1, s.qkv, (std::size_t)K_OFF * 2);
          enc.set_buffer(2, s.qkv, (std::size_t)V_OFF * 2);
        } else {
          enc.set_buffer(0, s.qh); enc.set_buffer(1, s.kh);
          enc.set_buffer(2, s.vh);
        }
        enc.set_buffer(3, fused_out ? s.ob : s.oh);
        enc.set_buffer(4, use_wide ? _attn_p_main_bq128
                                   : (main ? _attn_p_main : _attn_p_text));
        if (i8_ok) { _sage->bind(enc); }
        const unsigned bq = use_wide ? 128u : (unsigned)A_BQ;
        const unsigned wm = use_wide ? 8u : 4u;
        // Sage's int8 P*V on the video rows only (_fn_attn_main_i8_qk):
        // the prefix's blocks first on the int8 QK, then the video's
        // from their first block -- Q and O bound from its row, K and V
        // whole.
        const int nq_all = (rows + A_BQ - 1) / A_BQ;
        if (i8_ok && !use_wide && pv8_on && _sage->pv8_ready() &&
            _attn_band_nb > 0 && _attn_band_nb < nq_all &&
            _fn_attn_main_i8_qk.valid()) {
          const int nb = _attn_band_nb;
          const std::size_t r0 = (std::size_t)nb * A_BQ;
          enc.set_function(_fn_attn_main_i8_qk);
          enc.dispatch({32u * (unsigned)nb, 4u * (unsigned)NH, 1},
                       {32, 4, 1});
          enc.set_function(_fn_attn_main_i8);
          const std::size_t qrow = fused_qkv ? (std::size_t)3 * I
                                             : (std::size_t)HD;
          const std::size_t orow = fused_out ? (std::size_t)I
                                             : (std::size_t)HD;
          if (fused_qkv) {
            enc.set_buffer(0, s.qkv, ((std::size_t)Q_OFF + r0 * qrow) * 2);
          } else {
            enc.set_buffer(0, s.qh, r0 * qrow * 2);
          }
          enc.set_buffer(3, fused_out ? s.ob : s.oh, r0 * orow * 2);
          enc.set_buffer(4, _attn_p_band);
          // pv8_ready() above is what makes this bind; a false here
          // would leave row 0's binding on the video rows' dispatch.
          if (!_sage->bind(enc, (int)r0)) {
            if (sol_err.empty()) {
              sol_err = "sage_attn: the video rows' operands did not bind";
            }
            return;
          }
          enc.dispatch({32u * (unsigned)(nq_all - nb), 4u * (unsigned)NH,
                        1}, {32, 4, 1});
          _flops.attention(NH, dense, HD);
          return;
        }
        enc.dispatch({32 * (unsigned)(((unsigned)rows + bq - 1) / bq),
                      wm * (unsigned)NH, 1}, {32, wm, 1});
        _flops.attention(NH, dense, HD);
        return;
      }
      enc.set_function(_fn_sdpa);
      enc.set_buffer(0, s.qh); enc.set_buffer(1, s.kh);
      enc.set_buffer(2, s.vh); enc.set_buffer(3, s.oh);
      enc.set_constant(4, scale); enc.set_constant(5, rows);
      enc.set_constant(6, HD); enc.set_constant(7, NH);
      enc.set_constant(8, NH); enc.set_constant(9, rows);
      enc.set_constant(10, rows);
      enc.dispatch({32, (unsigned)NH, (unsigned)rows}, {32, 1, 1});
      _flops.attention(NH, dense, HD);
    };

    // One block. `modulated` selects the 50 main blocks (per-row AdaLN
    // and rope) from the 2 refiner blocks (neither).
    // `lora_layer` indexes the adapters' per-block factors -- the same
    // stack `modulated` selects, since the refiner blocks are exactly the
    // unmodulated ones.
    // The ANE feed-forward tier, armed once from the first forward's row
    // count. `ane_on_commit` is how a streamed block lets the split issue
    // its successor's read early; see the ANE split in the block.
    // A BANDED rank's modules take a band's rows a call, at a chunk the
    // band holds; the share opens at half a band.
    const int ane_seq = band > 0 ? band : seq;
    const int ane_chunk = ane_chunk_for_(band);
    const bool ane_on = _cfg.ane_ffn && ane_setup_(ane_seq, ane_chunk);
    const bool qkv_on =
        (_cfg.ane_qkv ||
         (!_ane_disabled && std::getenv("VPIPE_H3_ANE_QKV") != nullptr)) &&
        ane_qkv_setup_(ane_seq, ane_chunk);
    // Nothing staged by an earlier forward is taken for this one's: an
    // adapter's strength may have moved between the two.
    if (ane_on) { _ane->forget_staged(); }
    if (qkv_on) { _ane_qkv->forget_staged(); }
    // THE QKV TIER STAGES A BLOCK AHEAD. Its weights are needed before
    // the block's attention, so staged at the block's start they had
    // little GPU work to hide under: on the ANE worker's 4 threads the
    // CPU converted while the GPU idled -- MEASURED on the M4 Pro at 9.4k
    // rows, 16 ms a block for bf16 and 61-69 with lightx2v's Turbo LoRA
    // folded in. Block L+1's are staged instead as soon as block L's qkv
    // split is done with the slots, under L's attention and feed-forward.
    // (Staging on every core, as it now does, already hides most of it
    // behind the previous block's tail there; the slower CPU of a base M4
    // is where this matters.) A RESIDENT next block only: a streamed one
    // is not read yet, and an adapter whose factors stream with their
    // block (spilled) is not either -- staged without them, the ANE's rows
    // would silently lose the adapter. VPIPE_H3_ANE_NO_AHEAD=1 is the
    // A/B.
    const bool ahead_on =
        qkv_on && std::getenv("VPIPE_H3_ANE_NO_AHEAD") == nullptr;
    auto qkv_stage_ahead = [&](int nx) {
      if (!ahead_on || nx < 0 || nx >= c.n_layers ||
          (std::size_t)nx >= _blocks.size() ||
          _ane_qkv->queued(nx) || !_ane_qkv->may_split_next()) {
        return;
      }
      const Block& nb = _blocks[(std::size_t)nx];
      if (nb.qkv.empty() || !ane_qkv_eligible_(nx, nb) ||
          !lora_resident_(nx, &BlockLora::qkv)) {
        return;
      }
      ane_qkv_stage_(nx, nb, lora_stack_(false, nx, &BlockLora::qkv));
    };
    std::function<void()> ane_on_commit;
    // A streamed block's next read and its predecessor's promotion, run
    // ONCE at a split rank's first sum -- a band's, or an unbanded
    // block's tp_reduce -- after the commit there and before the CPU
    // waits for the sum, so they go under the block's GPU work as they
    // did under the block's own commit (which, with every sum awaited on
    // the CPU, comes only once the GPU is all but done).
    std::function<void()> tp_on_commit;
    // (read a forward: a test runs both orders in one process)
    const bool tp_late_prefetch =
        std::getenv("VPIPE_H3_TP_LATE_PREFETCH") != nullptr;
    // The GPU's feed-forward over rows [r0, r0 + n) of s.nm, IN PLACE: its
    // share of a split, a band of the banded block (from row 0 of its
    // band-sized s.nm), and the rows the ANE lost -- which still hold
    // their input, because the ANE writes a chunk back only once all of
    // it came out finite. The scratch is used from its first row.
    // `out`: where fc2 writes, at the same rows, in place of s.nm's (a
    // rank's band partial buffer, whose rows are the band's).
    auto ff_gpu = [&](const Block& b, const LoraStack& lo_fc1,
                      const LoraStack& lo_fc2, int r0, int n,
                      const SharedBuffer* out = nullptr) {
      if (n <= 0) { return; }
      const std::size_t e0 = (std::size_t)r0 * H;
      const bool head = r0 == 0;          // the dumps describe the head
      // s.qkv is free by now and is the only scratch wide enough to take
      // the activation, whichever path writes it.
      if (b.fc1.gu_inter) {
        // One GEMM: the epilogue holds each (gate, up) pair in one
        // accumulator fragment and stores silu(gate)*up straight into
        // s.qkv. No [rows, 2*ffn] intermediate is written and none is
        // read back -- which is the whole saving, since the arithmetic is
        // identical either way.
        const bool bm64 = _qmm_tile >= 1 &&
                          (b.fc1.bits == 8 ? _fn_qmm_swiglu8_bm64.valid()
                                           : _fn_qmm_swiglu4_bm64.valid());
        enc.set_function(b.fc1.bits == 8
                             ? (bm64 ? _fn_qmm_swiglu8_bm64 : _fn_qmm_swiglu8)
                             : (bm64 ? _fn_qmm_swiglu4_bm64
                                     : _fn_qmm_swiglu4));
        enc.set_buffer(0, b.fc1.codes); enc.set_buffer(1, b.fc1.scales);
        enc.set_buffer(2, b.fc1.qbias); enc.set_buffer(3, s.nm, e0 * 2);
        enc.set_buffer(4, s.qkv);
        enc.set_constant(5, H);
        enc.set_constant(6, 2 * FF);     // the FUSED width, not the output
        enc.set_constant(7, n);
        const int bm = bm64 ? 64 : 32;
        enc.dispatch({(unsigned)(((2 * FF + 31) / 32) * 32),
                      (unsigned)(((n + bm - 1) / bm) * 2), 2}, {32, 2, 2});
      } else {
        gemm_(enc, s.nm, e0, b.fc1, s.ff, 0, n, 2 * FF, H,
              &lo_fc1);
        if (head) {
          bdump("fc1", s.ff, 2 * FF);
          trip(trip_blk, 6, s.ff, (std::size_t)n * 2 * FF);
        }
        // fc1 is FUSED [gate | up], GATE first -- the diffusers SwiGLU
        // convention, not the llama one the rest of this tree follows.
        // In row bands (elt_rows): one grid of n x FF passed 2^31 at row
        // 149,796 and the kernel read and wrote other rows.
        enc.set_function(_fn_swiglu);
        enc.set_constant(3, FF);
        for (int f0 = 0; f0 < n; f0 += elt_ff) {
          const int fn = std::min(elt_ff, n - f0);
          enc.set_buffer(0, s.ff, (std::size_t)f0 * 2 * FF * 2);
          enc.set_buffer(1, s.qkv, (std::size_t)f0 * FF * 2);
          enc.set_constant(2, fn);
          enc.dispatch({(unsigned)(fn * FF), 1, 1}, {256, 1, 1});
        }
      }
      if (head) {
        bdump("swiglu", s.qkv, FF);
        trip(trip_blk, 7, s.qkv, (std::size_t)n * FF);
      }
      gemm_(enc, s.qkv, 0, b.fc2, out != nullptr ? *out : s.nm, e0, n, H,
            FF, &lo_fc2);
    };
    // A RANK'S PARTIAL SUM COMPLETED (Config::tp): s.nm holds this rank's
    // share of a projection's output, [rows, H]; the GPU's work is drained,
    // the partial handed to the channel and the other ranks' sum taken
    // back, and added on the GPU -- s.nm then holds the whole projection,
    // as one model would have, and the residual goes on as before. The
    // stream commits and waits here twice a block: what the exchange
    // costs beyond the link itself.
    // The partial is COPIED into an exchange buffer of its own: the
    // scratch is not one (ensure_scratch_ replaces it, and a transport
    // may keep a device's registration of what it is handed) -- a few MB
    // of text rows, or a sequence too short to band.
    auto tp_reduce = [&](int rows) {
      if (!c.tp.active() || !tp_err.empty()) { return; }
      const std::size_t bytes = (std::size_t)rows * (std::size_t)H * 2;
      if (!tp_buffer_(_tp_send, bytes) || !tp_buffer_(_tp_others, bytes)) {
        tp_err = "tensor parallel: no room for a block's partial sums";
        return;
      }
      enc.end();
      _flops.flush(stream);
      // A streamed block's next read and promotion, under the GPU work
      // just committed (tp_on_commit): an unbanded block -- a short clip,
      // a training sample -- drains for each sum, and its own commit
      // comes only after both.
      CommandStream::Fence f = stream.commit();
      if (tp_on_commit) { std::exchange(tp_on_commit, nullptr)(); }
      f.wait();
      std::memcpy(_tp_send.contents(), s.nm.contents(), bytes);
      std::string terr;
      if (!_tp_pipe->exchange_now(_tp_send.contents(), _tp_others.contents(),
                                  bytes, _tp_seq++, &terr)) {
        tp_err = "tensor parallel: " + terr;
      }
      enc = stream.begin_compute();
      mark = std::chrono::steady_clock::now();
      if (!tp_err.empty()) { return; }
      residual(s.nm, _tp_others, rows);
    };
    auto block = [&](const Block& b, const SharedBuffer& x, int rows,
                     bool modulated, int lora_layer) {
      const bool lref = !modulated;
      // A control block (ctl_mode) takes no adapter: the files name this
      // model's blocks, not the ControlNet's.
      auto stack_of = [&](lora::Factors BlockLora::* m) {
        return ctl_mode ? LoraStack{} : lora_stack_(lref, lora_layer, m);
      };
      const LoraStack lo_qkv = stack_of(&BlockLora::qkv);
      const LoraStack lo_out = stack_of(&BlockLora::out);
      const LoraStack lo_fc1 = stack_of(&BlockLora::fc1);
      const LoraStack lo_fc2 = stack_of(&BlockLora::fc2);
      // Stage this block's feed-forward weights for the ANE NOW, on the ANE
      // worker, so the conversion runs under the attention encoded below;
      // the split joins it. Refiner blocks run the text rows alone.
      const bool ane_ok =
          modulated && !ctl_mode && ane_on &&
          ane_eligible_(lora_layer, b, !lo_fc1.empty() || !lo_fc2.empty());
      const AneFeedForward::Plan ane_plan =
          ane_ok ? _ane->plan_block() : AneFeedForward::Plan::kGpu;
      const bool ane_block = ane_plan == AneFeedForward::Plan::kSplit;
      const bool ane_probe = ane_plan == AneFeedForward::Plan::kProbe;
      if ((ane_block || ane_probe) &&
          (lora_layer == 0 || _ane->needs_barrier())) {
        // A measured block after unsplit work -- GPU-mode blocks, or, for
        // block 0, the refiner, projections and modulation this forward
        // queued ahead of it: drain that first, so this block's split point
        // times its own work. Without the block-0 case every step's first
        // sample ran ~25% long and flipped an M5 Pro run off the split. See
        // AneFeedForward::needs_barrier.
        enc.end();
        _flops.flush(stream);
        stream.commit().wait();
        // The same stream: a fresh one is a new queue, and its first
        // commit costs ~1-1.9 ms against ~0.25 reused (gemm_i8.a_fresh_
        // stream_per_commit_costs).
        enc = stream.begin_compute();
        mark = std::chrono::steady_clock::now();
      }
      // The qkv tier, planned like the FF's. When qkv splits, ITS weights
      // are staged first -- they are needed before the attention -- and the
      // FF's move to just after the qkv join, where they still run under
      // the attention: the two share one ANE worker.
      const bool qkv_ok = modulated && !ctl_mode && qkv_on &&
                          ane_qkv_eligible_(lora_layer, b);
      const AneFeedForward::Plan qkv_plan =
          qkv_ok ? _ane_qkv->plan_block() : AneFeedForward::Plan::kGpu;
      const bool qkv_block = qkv_plan == AneFeedForward::Plan::kSplit;
      const bool qkv_probe = qkv_plan == AneFeedForward::Plan::kProbe;
      if ((qkv_block || qkv_probe) &&
          (lora_layer == 0 || _ane_qkv->needs_barrier())) {
        enc.end();
        _flops.flush(stream);
        stream.commit().wait();
        // The same stream: a fresh one is a new queue, and its first
        // commit costs ~1-1.9 ms against ~0.25 reused (gemm_i8.a_fresh_
        // stream_per_commit_costs).
        enc = stream.begin_compute();
        mark = std::chrono::steady_clock::now();
      }
      if (qkv_block) {
        // Unless it was staged a block ahead (qkv_stage_ahead).
        if (!_ane_qkv->queued(lora_layer)) {
          ane_qkv_stage_(lora_layer, b, lo_qkv);
        }
      } else if (ane_block) {
        ane_stage_(lora_layer, b, lo_fc1, lo_fc2);
      }
      rms(x, 0, b.n1, s.nm, 0, rows, H, c.norm_eps);
      bdump("n1", s.nm, H);
      trip(trip_blk, 0, s.nm, (std::size_t)rows * H);
      if (modulated) {
        modulate(s.nm, *mod_buf, mod_off * 2, s.adaln_idx, s.nm, rows,
                 6 * H, H, 0);
      }
      bdump("n1+mod", s.nm, H);
      psplit(t_elt);
      // ---- the qkv split: the ANE's rows of s.nm into the tail of s.qkv,
      // the GPU's head rows beside them, joined before anything reads it.
      //
      // THE GPU'S ROWS ARE COMMITTED FIRST: the normed input alone (the
      // ANE's input once it lands), the GPU's head rows straight behind it,
      // and only then is the staging joined and the ANE started -- the
      // rows begin() takes are known beforehand (planned_rows), so the GPU
      // never waits on the CPU. A block staged ahead (qkv_stage_ahead)
      // costs nothing either way; one staged at its own start -- a
      // streamed block, which is not read until its turn -- had the GPU
      // idle for the whole conversion, which now runs under its rows.
      if (qkv_block) {
        const int planned = _ane_qkv->planned_rows(rows);
        const int g_end = rows - planned;    // the GPU's rows: [0, g_end)
        const auto t_q0 = std::chrono::steady_clock::now();
        enc.end();
        _flops.flush(stream);
        metal_compute::CommandStream::Fence qfence = stream.commit();
        // The same stream: a fresh one is a new queue, and its first
        // commit costs ~1-1.9 ms against ~0.25 reused (gemm_i8.a_fresh_
        // stream_per_commit_costs).
        enc = stream.begin_compute();
        gemm_(enc, s.nm, 0, b.qkv, s.qkv, 0, g_end, 3 * I, H, &lo_qkv);
        enc.end();
        _flops.flush(stream);
        metal_compute::CommandStream::Fence gfence = stream.commit();
        const bool staged = _ane_qkv->join_stage(lora_layer);
        qfence.wait();
        int q_rows = 0;
        if (staged) {
          q_rows = _ane_qkv->begin(s.nm, s.qkv, rows);
        } else if (_mc->session() != nullptr) {
          _mc->session()->warn(fmt(
              "minimax-h3: staging block {}'s qkv for the ANE failed; it "
              "keeps the GPU", lora_layer));
        }
        gfence.wait();
        // The section so far, and the GPU's own time for its rows (its
        // buffer's execution window): the balancer's rate is the latter,
        // the on/off measurement the whole section (see finish()).
        const double sect = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_q0).count();
        double g_ms = gfence.gpu_times().gpu_s * 1000.0;
        if (!(g_ms > 0.0) || g_ms > sect) { g_ms = sect; }
        int q_lost = -1;
        if (q_rows > 0 &&
            !_ane_qkv->finish(lora_layer, rows, g_ms, sect - g_ms)) {
          q_lost = _ane_qkv->lost_row0();
        }
        _ane_qkv_rows_run +=
            q_lost >= 0 ? std::max(0, q_lost - (rows - q_rows)) : q_rows;
        enc = stream.begin_compute();
        mark = std::chrono::steady_clock::now();
        // THE GPU FALLBACK: `s.nm` is only the tier's input, so what the
        // ANE did not write -- rows it lost, or the planned ones it never
        // took -- is projected from it before anything reads s.qkv.
        auto qkv_gpu = [&](int r0, int r1) {
          if (r1 <= r0) { return; }
          gemm_(enc, s.nm, (std::size_t)r0 * H, b.qkv, s.qkv,
                (std::size_t)r0 * 3 * I, r1 - r0, 3 * I, H, &lo_qkv);
        };
        qkv_gpu(g_end, rows - q_rows);
        if (q_lost >= 0) { qkv_gpu(std::max(q_lost, rows - q_rows), rows); }
      } else if (qkv_probe) {
        // The GPU over every row, drained, for the on/off measurement.
        const auto t_q0 = std::chrono::steady_clock::now();
        enc.end();
        _flops.flush(stream);
        stream.commit().wait();
        const double q_drain_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_q0).count();
        enc = stream.begin_compute();
        const auto t_qg0 = std::chrono::steady_clock::now();
        gemm_(enc, s.nm, 0, b.qkv, s.qkv, 0, rows, 3 * I, H, &lo_qkv);
        enc.end();
        _flops.flush(stream);
        stream.commit().wait();
        _ane_qkv->note_probe(q_drain_ms,
                             std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - t_qg0)
                                 .count());
        enc = stream.begin_compute();
        mark = std::chrono::steady_clock::now();
      } else {
        gemm_(enc, s.nm, 0, b.qkv, s.qkv, 0, rows, 3 * I, H, &lo_qkv);
      }
      // The FF's staging, deferred from the block start when qkv split.
      if (qkv_block && ane_block) {
        ane_stage_(lora_layer, b, lo_fc1, lo_fc2);
      }
      // The qkv slots are free again (this block's split has finished, or
      // never ran): the next block's qkv, under this block's attention.
      if (modulated && !ctl_mode) { qkv_stage_ahead(lora_layer + 1); }
      bdump("qkv", s.qkv, 3 * I);
      trip(trip_blk, 2, s.qkv, (std::size_t)rows * 3 * I);
      psplit(t_qkv);
      // THE GATE'S WEIGHTS LIVE IN THE BRANCH'S BLOCK, so the block is
      // brought in whenever the hybrid is on at all -- not only when the
      // linear half runs. Under full cover this loads a block to use two
      // small tensors from it, which is the cheap side of a decision
      // whose expensive side would be a second accessor for the gate
      // alone; full cover only happens on clips of at most
      // (radius + 1) * chunk frames, which is not the geometry anyone
      // pays this for.
      if (modulated && !ctl_mode && vdn_on) {
        std::string verr;
        if (!_vdn->ensure_block(lora_layer, &verr)) {
          vdn_err = "VDN block " + std::to_string(lora_layer) + ": " + verr;
          return;
        }
        // Its own bucket: on the streamed path this is 89 MB of DISK per
        // block, which is not the branch's arithmetic and must not be
        // reported as it. Nothing is encoded here, so under the profile
        // the split measures the read alone.
        psplit(t_vdn_read);
      }
      // ---- VDN: the linear branch, on the RAW projection -------------
      //
      // HERE AND NOT LATER, because qk_norm and rope below rewrite
      // s.qkv IN PLACE and the branch shares this model's q/k/v. The
      // alternative -- snapshotting the three -- is 8.67 GB a block at
      // production geometry; running the whole branch first costs
      // nothing, since its readout is not wanted until after the out
      // projection anyway.
      //
      // Nothing is copied out: the strides below hand the branch H3's
      // own fused, per-head-grouped bf16 buffer where it lies, and the
      // video rows are addressed as the run they are inside the packed
      // sequence. See MetalVdnBranch::Inputs.
      if (modulated && !ctl_mode && vdn_linear) {
        minimax_h3::MetalVdnBranch::Inputs vi;
        vi.x = &s.nm;
        vi.q_raw = vi.k_raw = vi.v_raw = &s.qkv;
        vi.text_x = &s.nm;
        vi.text_k = vi.text_v = &s.qkv;
        vi.qkv_row_stride  = 3 * I;
        vi.qkv_head_stride = QKV_HSTRIDE;
        vi.qkv_bf16 = true;
        vi.x_bf16   = true;
        vi.out_bf16 = true;
        const std::size_t v0 = (std::size_t)L.video_start * 3 * I;
        vi.q_off = (v0 + (std::size_t)Q_OFF) * 2;
        vi.k_off = (v0 + (std::size_t)K_OFF) * 2;
        vi.v_off = (v0 + (std::size_t)V_OFF) * 2;
        // The prompt is rows [0, n_text), so its own offsets are the
        // field offsets alone.
        vi.text_x_off = 0;
        vi.text_k_off = (std::size_t)K_OFF * 2;
        vi.text_v_off = (std::size_t)V_OFF * 2;
        vi.x_off = (std::size_t)L.video_start * H * 2;
        minimax_h3::MetalVdnBranch::Geometry vg;
        vg.frames   = _vdn_frames;
        vg.grid_h   = in.video_grid_h;
        vg.grid_w   = in.video_grid_w;
        vg.text_len = n_text;
        std::string verr;
        if (!_vdn->encode(enc, lora_layer, vg, _vdn_bounds, vi, _vdn_ro,
                          &verr)) {
          vdn_err = "VDN block " + std::to_string(lora_layer) + ": " + verr;
          return;
        }
        ++_vdn_blocks_run;
        psplit(t_vdn);
      }
      // Per-HEAD RMS over head_dim, in place on the fused buffer, BEFORE
      // rope -- the reference's order. See QKV_HSTRIDE / Q_OFF above for
      // the two groupings the fused projection ships in.
      qk_norm(b.qn, rows, Q_OFF);
      qk_norm(b.kn, rows, K_OFF);
      if (fused_qkv) {
        rope_ip(rows, Q_OFF, modulated ? c.rope_rot() : 0);
        rope_ip(rows, K_OFF, modulated ? c.rope_rot() : 0);
      } else {
        trope(s.qh, rows, Q_OFF, modulated ? c.rope_rot() : 0);
        trope(s.kh, rows, K_OFF, modulated ? c.rope_rot() : 0);
        trope(s.vh, rows, V_OFF, 0);
      }
      psplit(t_prep);
      attn(rows, modulated, lora_layer);
      psplit(t_attn);
      if (!fused_out) {
        // Head-major [H, rows, D] back to the row-major [rows, I] the
        // out projection reads. The fused path had steel store it that
        // way to begin with.
        enc.set_function(_fn_transpose);
        enc.set_buffer(0, s.oh); enc.set_buffer(1, s.ob);
        enc.set_constant(2, NH); enc.set_constant(3, rows);
        enc.set_constant(4, HD);
        enc.dispatch({(unsigned)HD, (unsigned)rows, (unsigned)NH},
                     {(unsigned)HD, 1, 1});
      }
      // The softmax half's per-head gate. It scales a distribution that
      // renormalised to 1 over however little of the sequence it saw,
      // back toward the share it actually captured -- so it belongs
      // BEFORE the out projection, and it reads the same x the branch
      // did, which s.nm still holds until the GEMM below overwrites it.
      if (modulated && !ctl_mode && vdn_on) {
        std::string verr;
        if (!_vdn->encode_softmax_gate(enc, lora_layer, rows, s.nm, 0, true,
                                       H, s.ob, 0, &verr)) {
          vdn_err = "VDN gate " + std::to_string(lora_layer) + ": " + verr;
          return;
        }
        // Its OWN bucket. Without this the gate is charged to the out
        // projection below -- the next psplit -- which is why VDN's
        // o-proj read higher than the baseline's and looked like the
        // second adapter alone.
        psplit(t_sgate);
      }
      bdump("attn_out", s.ob, I);
      trip(trip_blk, 3, s.ob, (std::size_t)rows * I);
      gemm_(enc, s.ob, 0, b.out, s.nm, 0, rows, H, I,
            &lo_out);
      // DRAIN THE OUT PROJECTION HERE, before the branch's own
      // projection is encoded. Under VPIPE_H3_DIT_PROFILE a psplit
      // charges everything since the last one, so the VDN block below
      // was absorbing this GEMM and reporting it as branch cost --
      // which showed as an o-proj at 9.7 PFLOP/s, a number no kernel
      // can reach and the only reason the mistake was visible.
      // Inert without the profile.
      psplit(t_oproj);
      // ---- VDN: the linear readout into the residual stream ----------
      //
      // out = orig.to_out(gate * window_softmax) + to_out_linear(readout)
      // on VIDEO rows, which is the line the whole component exists to
      // add. The projection is the BRANCH's weight run by THIS model's
      // GEMM -- that is where the quantisation, the LoRA stack and the
      // steel routing live -- and the add is masked to the video run
      // because the window covers the global rows exactly, so anything
      // the branch put there would be counted twice.
      if (modulated && !ctl_mode && vdn_linear) {
        const metal_compute::SharedBuffer* wl =
            _vdn->out_linear(lora_layer);
        if (wl == nullptr || wl->empty()) {
          vdn_err = "VDN block " + std::to_string(lora_layer)
                    + ": no output projection";
          return;
        }
        Linear vl;
        vl.w = wl->subview(0, wl->byte_size());
        gemm_(enc, _vdn_ro, 0, vl, _vdn_proj, 0, L.num_video_rows, H, I,
              nullptr);
        residual(s.nm, _vdn_proj, L.num_video_rows, L.video_start);
        psplit(t_vdn);
      }
      tp_reduce(rows);
      bdump("o_proj", s.nm, H);
      trip(trip_blk, 4, s.nm, (std::size_t)rows * H);
      psplit(t_oproj);   // the dumps and tripwires only, by now
      if (modulated) { gated(x, s.nm, rows, 2 * H); }
      else           { residual(x, s.nm, rows); }
      bdump("x_after_attn", x, H);
      trip(trip_blk, 5, x, (std::size_t)rows * H);

      rms(x, 0, b.n2, s.nm, 0, rows, H, c.norm_eps);
      if (modulated) {
        modulate(s.nm, *mod_buf, mod_off * 2, s.adaln_idx, s.nm, rows,
                 6 * H, 4 * H, 3 * H);
      }
      bdump("n2+mod", s.nm, H);
      bsave(s.nm, rows, H);
      psplit(t_elt);
      // ---- the ANE split ----------------------------------------------
      //
      // The ANE takes the TAIL rows and the GPU the HEAD: every kernel
      // below reads from row 0, and rows are independent in a feed-forward,
      // so the split is exact. s.nm is the input and the output of both
      // halves, on disjoint rows.
      //
      // COMMIT the attention WITHOUT waiting, and only then join the
      // staging job: a resident stack otherwise commits only at the end of
      // the forward, so joining first would overlap nothing but the encode.
      // The ANE starts once s.nm is readable and BEFORE the GPU's half is
      // encoded, so it hides behind that whole half -- MEASURED on Krea-2,
      // encoding the GPU's gate/up first left only 48-62% of it hidden.
      //
      // AND THE GPU'S HALF IS COMMITTED BEFORE ANYTHING WAITS, as the qkv
      // split's is -- in a buffer of its OWN behind the attention's, so the
      // ANE still starts the moment the attention's retires (the Krea-2
      // loss above had the half in the attention's buffer, holding the ANE
      // back by all of it). A staging job running late, or begin()'s
      // dispatch and the encode behind it, no longer hold the GPU's rows
      // back.
      // The block feed-forward over rows [r0, r0 + n) (ff_gpu).
      auto gpu_ff = [&](int r0, int n) {
        ff_gpu(b, lo_fc1, lo_fc2, r0, n);
      };
      if (ane_block) {
        const int planned = _ane->planned_rows(rows);
        const int g_end = rows - planned;    // the GPU's rows: [0, g_end)
        const auto t_d0 = std::chrono::steady_clock::now();
        enc.end();
        _flops.flush(stream);
        metal_compute::CommandStream::Fence afence = stream.commit();
        // The same stream: a fresh one is a new queue, and its first
        // commit costs ~1-1.9 ms against ~0.25 reused (gemm_i8.a_fresh_
        // stream_per_commit_costs).
        enc = stream.begin_compute();
        gpu_ff(0, g_end);
        enc.end();
        _flops.flush(stream);
        metal_compute::CommandStream::Fence gfence = stream.commit();
        // A streamed block issues its successor's read here, under this
        // block's attention and both halves of its feed-forward -- at the
        // block's end it would hide behind little more than the gated add.
        // Safe for the reason that one is: it lands in the OTHER slot.
        if (ane_on_commit) { ane_on_commit(); }
        const bool staged = _ane->join_stage(lora_layer);
        afence.wait();
        int a_rows = 0;
        if (staged) {
          a_rows = _ane->begin(s.nm, s.nm, rows);
        } else if (_mc->session() != nullptr) {
          _mc->session()->warn(fmt(
              "minimax-h3: staging block {}'s weights for the ANE failed; "
              "it keeps the GPU feed-forward", lora_layer));
        }
        gfence.wait();
        // As the qkv split's: the GPU's own time for its rows is the
        // balancer's rate, the section so far the on/off measurement.
        const double sect = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_d0).count();
        double g_ms = gfence.gpu_times().gpu_s * 1000.0;
        if (!(g_ms > 0.0) || g_ms > sect) { g_ms = sect; }
        const bool ane_ok =
            a_rows <= 0 || _ane->finish(lora_layer, rows, g_ms, sect - g_ms);
        enc = stream.begin_compute();
        mark = std::chrono::steady_clock::now();
        // THE GPU FALLBACK, in place: the planned rows the ANE never took,
        // and the rows it lost -- which still hold their input, because
        // the ANE writes a chunk back only once all of it came out finite.
        gpu_ff(g_end, planned - a_rows);
        const int lost = ane_ok ? -1 : _ane->lost_row0();
        _ane_rows_run +=
            lost >= 0 ? std::max(0, lost - (rows - a_rows)) : a_rows;
        if (lost >= 0 && lost < rows) {
          const int r0 = std::max(lost, rows - a_rows);
          gpu_ff(r0, rows - r0);
        }
      } else if (ane_probe) {
        const auto t_d0 = std::chrono::steady_clock::now();
        enc.end();
        _flops.flush(stream);
        metal_compute::CommandStream::Fence afence = stream.commit();
        if (ane_on_commit) { ane_on_commit(); }
        afence.wait();
        const double ane_drain_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_d0).count();
        enc = stream.begin_compute();
        // The GPU over every row, drained, for the on/off measurement.
        const auto t_g0 = std::chrono::steady_clock::now();
        gpu_ff(0, rows);
        enc.end();
        _flops.flush(stream);
        stream.commit().wait();
        _ane->note_probe(ane_drain_ms,
                         std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - t_g0).count());
        enc = stream.begin_compute();
        mark = std::chrono::steady_clock::now();
      } else {
        gpu_ff(0, rows);
      }
      tp_reduce(rows);
      bdump("fc2", s.nm, H);
      trip(trip_blk, 8, s.nm, (std::size_t)rows * H);
      psplit(t_ff);
      if (modulated) { gated(x, s.nm, rows, 5 * H); }
      else           { residual(x, s.nm, rows); }
      bdump("x_after_ff", x, H);
      trip(trip_blk, 9, x, (std::size_t)rows * H);
      psplit(t_elt);
    };

    // THE BANDED BLOCK (band_rows: a long sequence's main blocks). Pass 1
    // projects each band and writes its q / k / v into the whole-sequence
    // head-major windows; pass 2 attends each band's queries over every
    // key, projects out, adds, and runs the feed-forward -- band by band,
    // in the band-sized nm / qkv / ob | ff. Every row's arithmetic is
    // block()'s, in block()'s order.
    auto modulate_band = [&](int r0, int n, int scale_off, int shift_off) {
      enc.set_function(_fn_modulate);
      enc.set_buffer(0, s.nm); enc.set_buffer(1, *mod_buf, mod_off * 2);
      enc.set_buffer(2, s.adaln_idx, (std::size_t)r0 * sizeof(int));
      enc.set_buffer(3, s.nm);
      enc.set_constant(4, H);
      enc.set_constant(5, 6 * H);
      enc.set_constant(6, scale_off);
      enc.set_constant(7, shift_off);
      enc.set_constant(8, n * H);
      enc.dispatch({(unsigned)(n * H), 1, 1}, {256, 1, 1});
    };
    // `sub`: what is added, from its row 0 -- the band's s.nm unless a
    // rank's partial buffer says otherwise.
    auto gated_band = [&](int r0, int n, int gate_off,
                          const SharedBuffer* sub = nullptr) {
      enc.set_function(_fn_gated);
      enc.set_buffer(0, s.x, (std::size_t)r0 * H * 2);
      enc.set_buffer(1, *mod_buf, mod_off * 2);
      enc.set_buffer(2, s.adaln_idx, (std::size_t)r0 * sizeof(int));
      enc.set_buffer(3, sub != nullptr ? *sub : s.nm);
      enc.set_constant(4, H);
      enc.set_constant(5, 6 * H);
      enc.set_constant(6, gate_off);
      enc.set_constant(7, n * H);
      enc.dispatch({(unsigned)(n * H), 1, 1}, {256, 1, 1});
    };
    const std::size_t rope_row =
        (std::size_t)(3 * c.rope_freq_dim) * sizeof(float);
    // `out_rows`: the window's rows (the sequence's; the prompt's for
    // the text refiner's bands).
    auto trope_band = [&](const SharedBuffer& dst, int r0, int n, int off,
                          int rot, int out_rows = 0) {
      enc.set_function(_fn_trope_band);
      enc.set_buffer(0, s.qkv); enc.set_buffer(1, dst);
      enc.set_buffer(2, s.rcos, (std::size_t)r0 * rope_row);
      enc.set_buffer(3, s.rsin, (std::size_t)r0 * rope_row);
      enc.set_constant(4, NH);
      enc.set_constant(5, n);
      enc.set_constant(6, HD);
      enc.set_constant(7, rot);
      enc.set_constant(8, 3 * I);
      enc.set_constant(9, off);
      enc.set_constant(10, QKV_HSTRIDE);
      enc.set_constant(11, out_rows > 0 ? out_rows : seq);
      enc.set_constant(12, r0);
      enc.dispatch({(unsigned)HD, (unsigned)n, (unsigned)NH},
                   {(unsigned)HD, 1, 1});
    };
    auto block_banded = [&](const Block& b, int layer) {
      // A control block (ctl_mode): no adapter, no ANE, no Sol or Sage.
      auto stack_of = [&](lora::Factors BlockLora::* m) {
        return ctl_mode ? LoraStack{} : lora_stack_(false, layer, m);
      };
      const LoraStack lo_qkv = stack_of(&BlockLora::qkv);
      const LoraStack lo_out = stack_of(&BlockLora::out);
      const LoraStack lo_fc1 = stack_of(&BlockLora::fc1);
      const LoraStack lo_fc2 = stack_of(&BlockLora::fc2);
      const int rot = c.rope_rot();
      // ---- THE ANE TIERS, BANDED (a rank's: band_rows keeps a whole
      // model's blocks whole under them). Planned and staged once for the
      // block as block() plans and stages them; then each BAND's rows are
      // split as block() splits its block's -- the qkv's in pass 1, the
      // feed-forward's in pass 2 -- the module taking a band's rows a call
      // (ane_setup_'s `seq`, at a chunk the band holds).
      const bool ane_ok =
          !ctl_mode && ane_on &&
          ane_eligible_(layer, b, !lo_fc1.empty() || !lo_fc2.empty());
      const AneFeedForward::Plan ane_plan =
          ane_ok ? _ane->plan_block() : AneFeedForward::Plan::kGpu;
      const bool ane_block = ane_plan == AneFeedForward::Plan::kSplit;
      const bool ane_probe = ane_plan == AneFeedForward::Plan::kProbe;
      const bool qkv_ok =
          !ctl_mode && qkv_on && ane_qkv_eligible_(layer, b);
      const AneFeedForward::Plan qkv_plan =
          qkv_ok ? _ane_qkv->plan_block() : AneFeedForward::Plan::kGpu;
      const bool qkv_block = qkv_plan == AneFeedForward::Plan::kSplit;
      const bool qkv_probe = qkv_plan == AneFeedForward::Plan::kProbe;
      // A measured block after unsplit work: drain that first (see
      // block() and AneFeedForward::needs_barrier).
      if (((ane_block || ane_probe) &&
           (layer == 0 || _ane->needs_barrier())) ||
          ((qkv_block || qkv_probe) &&
           (layer == 0 || _ane_qkv->needs_barrier()))) {
        enc.end();
        _flops.flush(stream);
        stream.commit().wait();
        enc = stream.begin_compute();
        mark = std::chrono::steady_clock::now();
      }
      if (qkv_block) {
        if (!_ane_qkv->queued(layer)) { ane_qkv_stage_(layer, b, lo_qkv); }
      } else if (ane_block) {
        ane_stage_(layer, b, lo_fc1, lo_fc2);
      }
      // One engine's rows of a band split with the other's: the GPU's
      // head rows committed behind the band's input, the staging joined,
      // the ANE started on the tail once the input is readable, both
      // joined -- block()'s choreography, a band at a time. `gpu(r0, n)`
      // encodes the GPU's rows [r0, r0 + n) of the band; `begin` starts
      // the ANE's (its rows back). The rows the ANE did not take, or
      // lost, are the GPU's after the join. Returns the ANE's rows.
      auto split_band = [&](AneFeedForward& ane, int n,
                            const std::function<void(int, int)>& gpu,
                            const std::function<int()>& begin, bool first,
                            const char* what) {
        const int planned = ane.planned_rows(n);
        const int g_end = n - planned;     // the GPU's rows: [0, g_end)
        const auto t0 = std::chrono::steady_clock::now();
        enc.end();
        _flops.flush(stream);
        metal_compute::CommandStream::Fence ifence = stream.commit();
        enc = stream.begin_compute();
        gpu(0, g_end);
        enc.end();
        _flops.flush(stream);
        metal_compute::CommandStream::Fence gfence = stream.commit();
        // A streamed block's successor read, under this band's work.
        if (first && ane_on_commit) { ane_on_commit(); }
        const bool staged = ane.join_stage(layer);
        ifence.wait();
        int a_rows = 0;
        if (staged) {
          a_rows = begin();
        } else if (first && _mc->session() != nullptr) {
          _mc->session()->warn(fmt(
              "minimax-h3: staging block {}'s {} for the ANE failed; it "
              "keeps the GPU", layer, what));
        }
        gfence.wait();
        const double sect = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        double g_ms = gfence.gpu_times().gpu_s * 1000.0;
        if (!(g_ms > 0.0) || g_ms > sect) { g_ms = sect; }
        int lost = -1;
        if (a_rows > 0 && !ane.finish(layer, n, g_ms, sect - g_ms)) {
          lost = ane.lost_row0();
          if (lost < 0 || lost >= n) { lost = n - a_rows; }
        }
        enc = stream.begin_compute();
        mark = std::chrono::steady_clock::now();
        gpu(g_end, planned - a_rows);
        if (lost >= 0) {
          const int r0 = std::max(lost, n - a_rows);
          gpu(r0, n - r0);
        }
        return lost >= 0 ? std::max(0, lost - (n - a_rows)) : a_rows;
      };
      // ...and the tier's PROBE, a band at a time: the GPU over every row,
      // drained, for the on/off measurement.
      auto probe_band = [&](AneFeedForward& ane, int n,
                            const std::function<void(int, int)>& gpu) {
        const auto t0 = std::chrono::steady_clock::now();
        enc.end();
        _flops.flush(stream);
        stream.commit().wait();
        const double drain_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        enc = stream.begin_compute();
        const auto tg = std::chrono::steady_clock::now();
        gpu(0, n);
        enc.end();
        _flops.flush(stream);
        stream.commit().wait();
        ane.note_probe(drain_ms, std::chrono::duration<double, std::milli>(
                                     std::chrono::steady_clock::now() - tg)
                                     .count());
        enc = stream.begin_compute();
        mark = std::chrono::steady_clock::now();
      };
      // A band's feed-forward from its band-sized s.nm into `out` (s.nm
      // itself, or a rank's partial buffer), the ANE's tail rows beside
      // the GPU's where the block splits.
      auto ff_band = [&](int n, const SharedBuffer& out, bool first) {
        auto gpu = [&](int r0, int m) {
          ff_gpu(b, lo_fc1, lo_fc2, r0, m, &out);
        };
        if (ane_block) {
          _ane_rows_run += split_band(
              *_ane, n, gpu, [&]() { return _ane->begin(s.nm, out, n); },
              first, "feed-forward");
        } else if (ane_probe) {
          probe_band(*_ane, n, gpu);
        } else {
          gpu(0, n);
        }
      };
      int k1 = 0;
      for (int r0 = 0; r0 < seq; r0 += band, ++k1) {
        const int n = std::min(band, seq - r0);
        rms(s.x, (std::size_t)r0 * H, b.n1, s.nm, 0, n, H, c.norm_eps);
        modulate_band(r0, n, H, 0);
        psplit(t_elt);
        auto gpu = [&](int q0, int m) {
          if (m <= 0) { return; }
          gemm_(enc, s.nm, (std::size_t)q0 * H, b.qkv, s.qkv,
                (std::size_t)q0 * 3 * I, m, 3 * I, H, &lo_qkv);
        };
        if (qkv_block) {
          _ane_qkv_rows_run += split_band(
              *_ane_qkv, n, gpu,
              [&]() { return _ane_qkv->begin(s.nm, s.qkv, n); }, k1 == 0,
              "qkv");
        } else if (qkv_probe) {
          probe_band(*_ane_qkv, n, gpu);
        } else {
          gpu(0, n);
        }
        psplit(t_qkv);
        qk_norm(b.qn, n, Q_OFF);
        qk_norm(b.kn, n, K_OFF);
        trope_band(s.qh, r0, n, Q_OFF, rot);
        trope_band(s.kh, r0, n, K_OFF, rot);
        trope_band(s.vh, r0, n, V_OFF, 0);
        psplit(t_prep);
      }
      // The FF's staging, deferred past the qkv's as block() defers it,
      // and the next block's qkv staged ahead, under this one's work.
      if (qkv_block && ane_block) { ane_stage_(layer, b, lo_fc1, lo_fc2); }
      if (!ctl_mode) { qkv_stage_ahead(layer + 1); }
      // The layer's attention, chosen as block() chooses it: Sol on its
      // routed layers (Sage on its exact half where both are on), Sage's
      // int8 kernels past its dense layers, else the dense kernel. Sage's
      // keys -- and V, under the int8 P*V -- once for the layer, the
      // band's queries before each band.
      const bool sol_here =
          sol_on && !ctl_mode && layer >= c.sol.dense_layers;
      // SPARK attends the whole layer at once, into the q window (dead
      // once Spark has gathered it), and each band copies its rows out.
      const bool spark_here =
          spark_on && !ctl_mode && layer >= c.spark.dense_layers;
      if (spark_here) {
        _spark->set_sage(sage_on && _sage && layer >= c.sage.dense_layers
                             ? _sage.get() : nullptr,
                         sage8);
        std::string serr;
        if (!_spark->encode(enc, s.qh, s.kh, s.vh, s.qh, NH, seq, HD,
                            L.video_start, L.num_video_rows, scale,
                            _spark_fwd, &serr)) {
          if (sol_err.empty()) { sol_err = "spark_attn: " + serr; }
        } else {
          spark_count_(NH, seq, L.num_video_rows, HD);
        }
      }
      // SOL OR SPARK UNDER THE MAP, likewise the whole layer at once into
      // the q window (each run's queries are gathered before its output
      // lands; the rows outside the video, written in place, are read by
      // their own dispatch alone).
      const bool vm_here =
          vm_sparse && !ctl_mode && layer >= vm_dense_layers;
      if (vm_here) {
        VmSparseArgs va;
        va.q = &s.qh; va.k = &s.kh; va.v = &s.vh; va.out = &s.qh;
        va.seq = seq; va.video_start = L.video_start; va.tpf = vm_tpf;
        va.bq = A_BQ; va.bk = A_BK; va.scale = scale; va.spark = vm_spark;
        va.sage = sage_on && _sage && layer >= c.sage.dense_layers
                      ? _sage.get() : nullptr;
        va.sage_cfg = sage8;
        std::string serr;
        if (!encode_vm_sparse_(enc, va, &serr) && sol_err.empty()) {
          sol_err = serr;
        }
      }
      const bool sage_here =
          !spark_here && !vm_here &&
          sage_on && !ctl_mode && _sage && layer >= c.sage.dense_layers &&
          (sol_here ? _sol->uses_matrix_cores()
                    : _fn_attn_bandv[0][pv8_on ? 3 : 1].valid());
      bool keys_ok = false;
      if (sage_here) {
        const MetalSageAttention::Operand ko{&s.kh, 0, HD, seq * HD};
        const MetalSageAttention::Operand vo{&s.vh, 0, HD, seq * HD};
        std::string gerr;
        keys_ok = _sage->prepare_keys(
            enc, ko, NH, NH, band, seq, HD,
            sol_here ? _sol->query_block() : A_BQ,
            sol_here ? _sol->key_block_unit() : A_BK,
            sol_here ? MetalSolAttention::compose(sage8) : sage8, &gerr,
            &vo);
        if (!keys_ok && sol_err.empty()) { sol_err = "sage_attn: " + gerr; }
      }
      // ...and Sol's: its key summaries, their statistics and the exact
      // threshold's covariance once for the layer -- every band attends
      // the same keys -- read by each band's call through Band::keys
      // (both Sol objects: the last band's reads the first's set).
      bool sol_keys = false;
      if (sol_here) {
        std::string kerr;
        sol_keys = _sol->prepare_keys(enc, s.kh, s.vh, NH, seq, seq, HD,
                                      _sol_fwd, &kerr);
        if (!sol_keys && sol_err.empty()) { sol_err = "sol_attn: " + kerr; }
      }
      // A band's attention over every key and its out projection, into
      // `out` from its row 0: s.nm, or a rank's partial buffer.
      auto attend_band = [&](int r0, int n, const SharedBuffer& out) {
        const bool full = n == band;
        const int fi = full ? 0 : 1;
        const int nqb = (n + A_BQ - 1) / A_BQ;
        // The band's query blocks before the video's (int8 P*V only).
        const int pre = std::max(
            0, std::min(_attn_bandq_nb - r0 / A_BQ, nqb));
        bool sage_ok = false;
        if (keys_ok) {
          const MetalSageAttention::Operand qo{
              &s.qh, (std::size_t)r0 * HD, HD, seq * HD};
          std::string gerr;
          sage_ok = _sage->prepare_queries(enc, qo, n, &gerr);
          if (sage_ok && pv8_on != _sage->pv8_ready()) {
            sage_ok = false;
            gerr = "the int8 P*V's operands were not made";
          }
          if (!sage_ok && sol_err.empty()) {
            sol_err = "sage_attn: " + gerr;
          }
        }
        if (spark_here || vm_here) {
          _head_rows.encode(enc, s.qh, (std::size_t)r0 * HD * 2, seq, 0,
                            s.oh, 0, n, 0, NH, HD, n);
          enc.set_function(_fn_transpose);
          enc.set_buffer(0, s.oh); enc.set_buffer(1, s.ob);
          enc.set_constant(2, NH); enc.set_constant(3, n);
          enc.set_constant(4, HD);
          enc.dispatch({(unsigned)HD, (unsigned)n, (unsigned)NH},
                       {(unsigned)HD, 1, 1});
        } else if (sol_here) {
          // Sol reads and writes a band's rows in ONE layout, so the
          // band's queries are gathered into their own [H, n, D]. 64-bit
          // offsets (HeadRowCopy): a head's start in the whole window is
          // h * seq * HD, past 2^31 for the last heads from ~305k rows
          // (2560 x 1440 x ~290 frames) -- a 32-bit product turned
          // negative there and those heads attended with another
          // buffer's rows.
          MetalSolAttention* so = full ? _sol.get() : _sol_tail.get();
          _head_rows.encode(enc, s.qh, (std::size_t)r0 * HD * 2, seq, 0,
                            s.qb, 0, n, 0, NH, HD, n);
          sol::Config sc = _sol_fwd;
          sc.sink_start  = 0;
          sc.sink_tokens = L.video_start;
          so->set_sage(sage_ok ? _sage.get() : nullptr);
          MetalSolAttention::Band bd;
          bd.q_tokens = n;
          bd.k_tokens = seq;
          bd.q_rows   = n;
          bd.k_rows   = seq;
          bd.q_off    = r0;
          bd.q_row0   = 0;
          bd.keys     = sol_keys ? _sol.get() : nullptr;
          std::string serr;
          if (!so->encode(enc, s.qb, s.kh, s.vh, s.oh, NH, NH, bd, HD, scale,
                          sc, &serr)) {
            if (sol_err.empty()) { sol_err = "sol_attn: " + serr; }
          } else {
            _flops.add(_sol_flops.routed(
                attention_flops(NH, (long long)n * seq, HD),
                so->total_blocks()));
            _sol_routed_total += so->total_blocks();
          }
          enc.set_function(_fn_transpose);
          enc.set_buffer(0, s.oh); enc.set_buffer(1, s.ob);
          enc.set_constant(2, NH); enc.set_constant(3, n);
          enc.set_constant(4, HD);
          enc.dispatch({(unsigned)HD, (unsigned)n, (unsigned)NH},
                       {(unsigned)HD, 1, 1});
        } else if (sage_ok && pre > 0 && _fn_attn_bandv[fi][2].valid() &&
                   (pre == nqb || !_attn_p_bandq_rest.empty())) {
          // Under the int8 P*V: the band's prompt, conditioning and
          // soundtrack rows on the int8 QK alone, as the whole sequence's
          // are -- the whole band, or its leading blocks and then its
          // video blocks on the P*V.
          const std::size_t qr = (std::size_t)pre * A_BQ;
          enc.set_function(_fn_attn_bandv[fi][2]);
          enc.set_buffer(0, s.qh, (std::size_t)r0 * HD * 2);
          enc.set_buffer(1, s.kh);
          enc.set_buffer(2, s.vh);
          enc.set_buffer(3, s.ob);
          enc.set_buffer(4, full ? _attn_p_bandq : _attn_p_bandq_tail);
          _sage->bind(enc);
          if (vmask_on) { bind_vm(enc, r0); }
          enc.dispatch({32u * (unsigned)pre, 4u * (unsigned)NH, 1},
                       {32, 4, 1});
          if (pre < nqb) {
            enc.set_function(_fn_attn_bandv[fi][3]);
            enc.set_buffer(0, s.qh, ((std::size_t)r0 + qr) * HD * 2);
            enc.set_buffer(1, s.kh);
            enc.set_buffer(2, s.vh);
            enc.set_buffer(3, s.ob, qr * I * 2);
            enc.set_buffer(4, _attn_p_bandq_rest);
            if (vmask_on) { bind_vm(enc, r0 + (int)qr); }
            if (!_sage->bind(enc, (int)qr)) {
              if (sol_err.empty()) {
                sol_err = "sage_attn: the video rows' operands did not bind";
              }
            } else {
              enc.dispatch({32u * (unsigned)(nqb - pre),
                            4u * (unsigned)NH, 1}, {32, 4, 1});
            }
          }
          _flops.attention(NH, vmask_on ? vm_attention_pairs(r0, n)
                                         : (long long)n * seq, HD);
        } else {
          enc.set_function(
              _fn_attn_bandv[fi][sage_ok ? (pv8_on ? 3 : 1) : 0]);
          enc.set_buffer(0, s.qh, (std::size_t)r0 * HD * 2);
          enc.set_buffer(1, s.kh);
          enc.set_buffer(2, s.vh);
          enc.set_buffer(3, s.ob);
          enc.set_buffer(4, full ? _attn_p_bandq : _attn_p_bandq_tail);
          if (sage_ok) { _sage->bind(enc); }
          if (vmask_on) { bind_vm(enc, r0); }
          enc.dispatch({32 * (unsigned)nqb, 4 * (unsigned)NH, 1},
                       {32, 4, 1});
          _flops.attention(NH, vmask_on ? vm_attention_pairs(r0, n)
                                         : (long long)n * seq, HD);
        }
        psplit(t_attn);
        gemm_(enc, s.ob, 0, b.out, out, 0, n, H, I, &lo_out);
        psplit(t_oproj);
      };
      if (!c.tp.active()) {
        for (int r0 = 0; r0 < seq; r0 += band) {
          const int n = std::min(band, seq - r0);
          attend_band(r0, n, s.nm);
          gated_band(r0, n, 2 * H);
          rms(s.x, (std::size_t)r0 * H, b.n2, s.nm, 0, n, H, c.norm_eps);
          modulate_band(r0, n, 4 * H, 3 * H);
          psplit(t_elt);
          ff_band(n, s.nm, r0 == 0);
          psplit(t_ff);
          gated_band(r0, n, 5 * H);
          psplit(t_elt);
        }
        return;
      }
      // A RANK'S BANDS, PIPELINED (TpOverlap). Each band's out projection
      // and fc2 yield PARTIAL sums, exchanged while the GPU works on: in
      // GPU order step i runs A(i) -- band i's attention and out
      // projection, its partial posted -- then B(i - 1) -- band i - 1's
      // sum added, its feed-forward, its fc2 partial posted -- then
      // C(i - 2) -- that sum added. So band i's first exchange crosses
      // under A(i + 1) and its second under A(i + 2); what is left
      // exposed is the last band's fc2, once a block. Posts go out in the
      // order the GPU signals them and every rank posts alike.
      // VPIPE_H3_TP_LAG=0 runs the same steps band after band -- no
      // overlap, the same arithmetic to the bit (read per block, so one
      // process can run both).
      // A band's partials live in buffers of their own -- two bands of
      // out projections, two of fc2s -- never in the band scratch the next
      // step writes; the GPU's tracked hazards order a slot's next writer
      // after its last reader, and its next exchange after that.
      const int nb = (seq + band - 1) / band;
      const std::size_t pb = (std::size_t)band * (std::size_t)H * 2;
      for (int k = 0; k < 4; ++k) {
        for (SharedBuffer* sb : {&_tp_part[k], &_tp_recv[k]}) {
          if (!tp_buffer_(*sb, pb, true)) {
            tp_err = "tensor parallel: no room for a band's partial sums";
            return;
          }
        }
      }
      const int lag = []() {
        const char* e = std::getenv("VPIPE_H3_TP_LAG");
        return e != nullptr && std::atoi(e) == 0 ? 0 : 1;
      }();
      std::vector<std::uint64_t> va((std::size_t)nb), vc((std::size_t)nb);
      // A handoff's signal is encoded between encoders, into the open
      // command buffer, after the dispatch that wrote its partial (a
      // buffer splits only at the next op, so that dispatch is in it).
      // Posted and signaled together, so the posts' order is the
      // signals'.
      auto post = [&](int slot, int n) {
        const TpOverlap::Ticket t =
            _tp_pipe->post(slot, _tp_part[slot], _tp_recv[slot],
                           (std::size_t)n * (std::size_t)H * 2, _tp_seq++);
        enc.end();
        stream.encode_signal(*t.ready, t.ready_at);
        enc = stream.begin_compute();
        return t.done_at;
      };
      // A SUM IS AWAITED ON THE CPU, never by a committed command buffer:
      // what is encoded so far -- the partial's signal and the work that
      // hides the exchange -- is committed, the CPU waits for the sum,
      // and only then is the buffer that reads it opened. A GPU parked on
      // an event only the PEER's progress sets is killed by the watchdog
      // when the peer falls behind ("GPU Timeout" on both ranks, every
      // later buffer "Ignored"): seen on two Macs over a slow link, step
      // 0. The overlap is kept -- the work between a post and its sum is
      // committed before the wait and runs under it; MEASURED on two
      // Macs at 832 x 480 x 73, the warm denoise as before (29.8-29.9 s
      // either way), the clip the same to the bit. The wait watches for
      // a fault: the newest buffer committed at a sum, and once it has
      // completed, the stream's latch (wait_ok()) -- the partial's signal
      // may sit in an earlier buffer the stream's auto-split committed,
      // whose fault reaches only the latch; unwatched, the signal never
      // comes and both ranks wait for ever. A failure releases the waits
      // and is read after the bands (_tp_pipe->failed()).
      CommandStream::Fence tp_fence;
      auto await = [&](std::uint64_t v) {
        enc.end();
        _flops.flush(stream);
        if (CommandStream::Fence f = stream.commit(); f.valid()) {
          tp_fence = std::move(f);
        }
        if (tp_on_commit) { std::exchange(tp_on_commit, nullptr)(); }
        (void)_tp_pipe->wait_done(v, [&tp_fence]() {
          return tp_fence.errored() ||
                 (tp_fence.completed() && !tp_fence.wait_ok());
        });
        // Satisfied already; kept so the GPU's order says what it reads.
        stream.encode_wait(_tp_pipe->done(), v);
        enc = stream.begin_compute();
      };
      auto step_a = [&](int k) {
        const int r0 = k * band, n = std::min(band, seq - r0);
        attend_band(r0, n, _tp_part[k & 1]);
        va[(std::size_t)k] = post(k & 1, n);
      };
      // VPIPE_TP_TRACE=2 (a debugging aid): the GPU drained around each
      // band's sums, the add checked on the CPU -- the GPU's p + others
      // against the bytes the channel wrote -- and the band's residual
      // rows hashed, for two ranks' logs to be compared.
      static const int tp_trace = []() {
        const char* e = std::getenv("VPIPE_TP_TRACE");
        return e != nullptr ? std::atoi(e) : 0;
      }();
      std::vector<std::uint16_t> tr_p, tr_o;
      auto bf16_f = [](std::uint16_t h) {
        const std::uint32_t u = (std::uint32_t)h << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
      };
      auto fnv = [](const void* q, std::size_t nb_) {
        std::uint64_t h = 1469598103934665603ull;
        const auto* c8 = static_cast<const unsigned char*>(q);
        for (std::size_t i = 0; i < nb_; ++i) {
          h = (h ^ c8[i]) * 1099511628211ull;
        }
        return h;
      };
      auto drain = [&]() {
        enc.end();
        stream.commit().wait();
        enc = stream.begin_compute();
      };
      auto checked_add = [&](const char* what, int k, int n,
                             const SharedBuffer& p, const SharedBuffer& o) {
        const std::size_t ne = (std::size_t)n * (std::size_t)H;
        if (tp_trace >= 2) {
          drain();
          const auto* pp = static_cast<const std::uint16_t*>(p.contents());
          const auto* oo = static_cast<const std::uint16_t*>(o.contents());
          tr_p.assign(pp, pp + ne);
          tr_o.assign(oo, oo + ne);
        }
        residual(p, o, n);
        if (tp_trace >= 2) {
          drain();
          const auto* q = static_cast<const std::uint16_t*>(p.contents());
          std::size_t bad = 0, first = ne;
          for (std::size_t i = 0; i < ne; ++i) {
            const float want = bf16_f(tr_p[i]) + bf16_f(tr_o[i]);
            const float got = bf16_f(q[i]);
            if (std::fabs(got - want) > std::fabs(want) * 0.0079f + 1e-30f) {
              if (bad++ == 0) { first = i; }
            }
          }
          std::fprintf(stderr, "[tp-add] layer %d band %d %s rows %d bad %zu "
                       "first-row %zd p %016llx o %016llx sum %016llx\n",
                       layer, k, what, n, bad,
                       bad > 0 ? (std::ptrdiff_t)(first / (std::size_t)H)
                               : (std::ptrdiff_t)-1,
                       (unsigned long long)fnv(tr_p.data(), ne * 2),
                       (unsigned long long)fnv(tr_o.data(), ne * 2),
                       (unsigned long long)fnv(q, ne * 2));
        }
      };
      auto x_hash = [&](int k, int n) {
        if (tp_trace < 2) { return; }
        drain();
        const auto* xb = static_cast<const unsigned char*>(s.x.contents()) +
                         (std::size_t)k * band * H * 2;
        std::fprintf(stderr, "[tp-x] layer %d band %d x %016llx\n", layer,
                     k, (unsigned long long)fnv(xb, (std::size_t)n * H * 2));
      };
      auto step_b = [&](int k) {
        const int r0 = k * band, n = std::min(band, seq - r0);
        const SharedBuffer& p = _tp_part[k & 1];
        await(va[(std::size_t)k]);
        checked_add("attn", k, n, p, _tp_recv[k & 1]);
        gated_band(r0, n, 2 * H, &p);
        rms(s.x, (std::size_t)r0 * H, b.n2, s.nm, 0, n, H, c.norm_eps);
        modulate_band(r0, n, 4 * H, 3 * H);
        psplit(t_elt);
        ff_band(n, _tp_part[2 + (k & 1)], k == 0);
        psplit(t_ff);
        vc[(std::size_t)k] = post(2 + (k & 1), n);
      };
      auto step_c = [&](int k) {
        const int r0 = k * band, n = std::min(band, seq - r0);
        const SharedBuffer& p = _tp_part[2 + (k & 1)];
        await(vc[(std::size_t)k]);
        checked_add("ff", k, n, p, _tp_recv[2 + (k & 1)]);
        gated_band(r0, n, 5 * H, &p);
        psplit(t_elt);
        x_hash(k, n);
      };
      for (int i = 0; i < nb + 2 * lag; ++i) {
        if (i < nb) { step_a(i); }
        if (i - lag >= 0 && i - lag < nb) { step_b(i - lag); }
        if (i - 2 * lag >= 0 && i - 2 * lag < nb) { step_c(i - 2 * lag); }
      }
      if (_tp_pipe->failed()) {
        tp_err = "tensor parallel: " + _tp_pipe->error();
      }
    };

    // THE TEXT REFINER IN BANDS (text_band_rows), for a prompt longer
    // than a main band: block()'s refiner block as block_banded runs a
    // main one -- pass 1 each band's normed rows, q|k|v and q / k norms,
    // its q / k / v into the head-major windows at the prompt's length
    // (unrotated, as block() leaves the refiner's); pass 2 each band's
    // queries over every prompt key, its out projection, residual and
    // feed-forward -- in the band-sized nm / qkv / ob | ff, which a
    // whole refiner over the prompt would overrun. A rank completes each
    // band's partial sums as block() completes the whole prompt's.
    auto refiner_banded = [&](const Block& b, int ri) {
      const LoraStack lo_qkv = lora_stack_(true, ri, &BlockLora::qkv);
      const LoraStack lo_out = lora_stack_(true, ri, &BlockLora::out);
      const LoraStack lo_fc1 = lora_stack_(true, ri, &BlockLora::fc1);
      const LoraStack lo_fc2 = lora_stack_(true, ri, &BlockLora::fc2);
      for (int r0 = 0; r0 < n_text; r0 += tband) {
        const int n = std::min(tband, n_text - r0);
        rms(s.txt, (std::size_t)r0 * H, b.n1, s.nm, 0, n, H, c.norm_eps);
        psplit(t_elt);
        gemm_(enc, s.nm, 0, b.qkv, s.qkv, 0, n, 3 * I, H, &lo_qkv);
        psplit(t_qkv);
        qk_norm(b.qn, n, Q_OFF);
        qk_norm(b.kn, n, K_OFF);
        trope_band(s.qh, r0, n, Q_OFF, 0, n_text);
        trope_band(s.kh, r0, n, K_OFF, 0, n_text);
        trope_band(s.vh, r0, n, V_OFF, 0, n_text);
        psplit(t_prep);
      }
      for (int r0 = 0; r0 < n_text; r0 += tband) {
        const int n = std::min(tband, n_text - r0);
        const int ti = n == tband ? 0 : 1;
        enc.set_function(_fn_attn_tband[ti]);
        enc.set_buffer(0, s.qh, (std::size_t)r0 * HD * 2);
        enc.set_buffer(1, s.kh);
        enc.set_buffer(2, s.vh);
        enc.set_buffer(3, s.ob);
        enc.set_buffer(4, _attn_p_tband[ti]);
        enc.dispatch({32 * (unsigned)((n + A_BQ - 1) / A_BQ),
                      4 * (unsigned)NH, 1}, {32, 4, 1});
        _flops.attention(NH, (long long)n * n_text, HD);
        psplit(t_attn);
        gemm_(enc, s.ob, 0, b.out, s.nm, 0, n, H, I, &lo_out);
        tp_reduce(n);
        psplit(t_oproj);
        residual(s.txt, s.nm, n, r0);
        rms(s.txt, (std::size_t)r0 * H, b.n2, s.nm, 0, n, H, c.norm_eps);
        psplit(t_elt);
        ff_gpu(b, lo_fc1, lo_fc2, 0, n);
        tp_reduce(n);
        psplit(t_ff);
        residual(s.txt, s.nm, n, r0);
        psplit(t_elt);
        if (!tp_err.empty()) { return; }
      }
    };

    // Block 0's qkv, under the embeddings, the refiner and the modulation
    // encoded below (qkv_stage_ahead).
    qkv_stage_ahead(0);

    // ---- 1. project each modality into the packed sequence -----------
    // Every modality's rows are CONTIGUOUS in the FL2VA layout, so the
    // reference's three index_copy scatters are plain destination
    // offsets here. Video is the one split: its rows are the
    // conditioning block AND the target block, which are not adjacent.
    // Each modality arrives as one buffer in ITS OWN row order and is
    // scattered into the packed sequence run by run. `t2va` / `fl2va`
    // give video two runs (the conditioning block and the target) and
    // audio one; `ref2va` gives one run per reference plus the target,
    // and interleaves the two modalities -- so the destination offsets
    // are read from the layout rather than derived from a start and a
    // count. Every run is still CONTIGUOUS, so this is the same number
    // of GEMMs it always was, just addressed properly.
    {
      std::size_t src = 0;
      for (const h3::RowRun& r : L.video_runs) {
        if (r.count > 0) {
          gemm_(enc, *in.video, src * VPE, _video_patch, s.x,
                (std::size_t)r.start * H, r.count, H, VPE);
        }
        src += (std::size_t)r.count;
      }
    }
    if (in.audio != nullptr) {
      std::size_t src = 0;
      for (const h3::RowRun& r : L.audio_runs) {
        if (r.count > 0) {
          gemm_(enc, *in.audio, src * AC, _audio_patch, s.x,
                (std::size_t)r.start * H, r.count, H, AC);
        }
        src += (std::size_t)r.count;
      }
    }
    {
      // A pre-seam dial (set_dials) is condition_proj with its bias
      // patched: `_dial_bias` swapped in for `b` while these GEMMs are
      // encoded, and back however the block is left. Both stay alive in
      // members, so the encoded work reads the patched one either way.
      struct BiasSwap {
        SharedBuffer& a;
        SharedBuffer& b;
        bool on;
        BiasSwap(SharedBuffer& x, SharedBuffer& y)
            : a(x), b(y), on(!y.empty())
        {
          if (on) { std::swap(a, b); }
        }
        ~BiasSwap()
        {
          if (on) { std::swap(a, b); }
        }
      } bias_swap(_cond_proj.b, _dial_bias);
      const Linear& cond = _cond_proj;
      // A prompt longer than a band is projected a text band at a time, on
      // the whole prompt's route: every scratch a GEMM grows (the int8
      // context's activations among them) is booked at a band's rows.
      if (tband > 0) {
        _route_rows = n_text;
        for (int r0 = 0; r0 < n_text; r0 += tband) {
          gemm_(enc, *in.text, (std::size_t)r0 * c.text_dim, cond, s.txt,
                (std::size_t)r0 * H, std::min(tband, n_text - r0), H,
                c.text_dim);
        }
        _route_rows = 0;
      } else {
        gemm_(enc, *in.text, 0, cond, s.txt, 0, n_text, H, c.text_dim);
      }
    }
    psplit(t_in);

    // ---- 2. the text refiner -----------------------------------------
    for (std::size_t ri = 0; ri < _refiner.size(); ++ri) {
      if (tap != nullptr) {
        tap_copy(s.txt, 0, tap->refiner_in,
                 ri * (std::size_t)n_text * H, (std::size_t)n_text * H);
      }
      if (tband > 0) {
        // On the whole prompt's GEMM routes, as a main band takes the
        // sequence's.
        _route_rows = n_text;
        refiner_banded(_refiner[ri], (int)ri);
        _route_rows = 0;
      } else {
        block(_refiner[ri], s.txt, n_text, false, (int)ri);
      }
      if (!tp_err.empty()) { return fail(tp_err); }
    }
    if (tap != nullptr) {
      tap_copy(s.txt, 0, tap->refiner_out, 0, (std::size_t)n_text * H);
    }
    // Its final norm writes straight into the packed sequence's text
    // rows, which are rows [0, n_text) -- no separate copy.
    rms(s.txt, 0, _refiner_final_norm, s.x, 0, n_text, H, c.final_norm_eps);
    // The post seam's dials, where the DiT reads the prompt: the model's
    // constant shift, then this forward's (a time curve's branch) -- each
    // added to every prompt row in bf16, as ComfyUI's dial wrappers add
    // `context + shift` one after the other.
    const SharedBuffer* const shifts[] = {&_dial_post, in.text_shift};
    for (const SharedBuffer* sh : shifts) {
      if (sh == nullptr || sh->empty()) { continue; }
      enc.set_function(_fn_bias_add);
      enc.set_buffer(0, s.x, 0);
      enc.set_buffer(1, *sh);
      enc.set_constant(2, H);
      enc.set_constant(3, (unsigned)((std::size_t)n_text * H));
      enc.dispatch({(unsigned)((std::size_t)n_text * H), 1, 1}, {256, 1, 1});
    }
    if (_cap_text) {
      enc.end();
      _flops.flush(stream);
      stream.commit().wait();
      const auto* p = static_cast<const std::uint16_t*>(s.x.contents());
      _cap_text_rows.assign(p, p + (std::size_t)n_text * H);
      enc = stream.begin_compute();
      mark = std::chrono::steady_clock::now();
    }
    psplit(t_in);
    xdump("after refiner write");

    // ---- weight prefetch (VPIPE_H3_NO_PREFETCH=1 disables) -----------
    // The streamed path reads block L, encodes it, then commits AND
    // WAITS before the weights free -- so the disk and the GPU take
    // strict turns. MEASURED at 960x544: ~160 ms of read against ~2.6 s
    // of GPU per block, all of it real disk (1.4-1.6 GB/s, on EVERY
    // pass, because 8.9 GB of streamed weights cannot stay cached).
    //
    // Issuing block L+1's read between the commit and the wait overlaps
    // it with GPU work already in flight. Nothing about the encoded work
    // changes -- same bytes, same order, same output. This is
    // scheduling, not arithmetic.
    //
    // Depth is structurally ONE: a single outstanding read into a single
    // spare Block. That is what keeps a tight box safe -- no queue can
    // run away, and the extra live memory is exactly one block.
    //
    // DECLARATION ORDER MATTERS. Members destroy in reverse, so `fut`
    // goes FIRST and its destructor blocks until the reader finishes --
    // which is what keeps `blk`, the buffer that reader is writing into,
    // alive until then. Reordering these is a use-after-free on every
    // early return out of this loop (stop, GPU error, alloc failure).
    //
    // `slot` is which of the two reusable destinations the outstanding
    // read is filling, or -1 when it is filling `blk` -- the per-block
    // allocation this falls back to for a checkpoint the slots cannot
    // serve. The two modes never run at once, but the same outstanding
    // read has to be joinable either way, so both destinations live here.
    struct PrefetchSlot {
      Block             blk;
      int               layer = -1;
      int               slot  = -1;
      std::future<bool> fut;
    } pf;
    const bool pf_on = _stream_blocks &&
                       std::getenv("VPIPE_H3_NO_PREFETCH") == nullptr;
    int pf_started = 0, pf_hit = 0;
    // The next layer that will actually be STREAMED. Resident blocks are
    // skipped -- prefetching one would read bytes the forward already
    // has. Safe to look ahead: promotion only ever adds the block just
    // finished, never one further down the stack.
    auto pf_next = [&](int from) {
      for (int n = from; n < c.n_layers; ++n) {
        const bool h = n < (int)_blocks.size() &&
                       !_blocks[(std::size_t)n].qkv.empty();
        if (!h) { return n; }
      }
      return -1;
    };

    // PROMOTION UNDER THE NEXT BLOCK. A block residency keeps is copied
    // out of its slot, kept and wired: ~60 ms of host work a 735 MB block
    // on the M5 Ultra (copy 39, mlock 21), which sat between the block's
    // wait and the next block's encode with the GPU idle -- 3.1 s of a
    // first forward, a fifth of it at 1344x768. Now the next block is
    // encoded and committed FIRST and the promotion runs under its GPU
    // work. Two orders hold it together. The COPY empties the slot, and
    // the next block's read wants that slot back -- so the block moves
    // into a SPARE at the wait (_slot_spare; the slot takes the spare's
    // buffers) and is copied from there beside the read. Without a spare
    // (the box will not take one more block, or VPIPE_H3_NO_PROMOTE_SPARE)
    // the copy runs out of the slot before anything refills it: the read
    // issue_prefetch starts (from the block's end or the ANE split), a
    // synchronous refill, a slot rebuild or teardown -- and at 640x352 x
    // 124 that put the copy in front of every read (43 ms of a 131 ms
    // block). And the adapter factors are kept AT THE WAIT, while the
    // streamed set still holds this block's: the next block's fill_lora_
    // overwrites it, and keep_lora_ after that would keep nothing,
    // silently -- the block kept without its adapter.
    // VPIPE_H3_PROMOTE_INLINE=1 promotes in line (the A/B).
    struct PendingKeep {
      int layer = -1;
      Block* src = nullptr;   // the spare, or the block's slot
      std::size_t nb = 0;     // booked: the kept block + its factors
      std::size_t nl = 0;     // of which the factors
      bool copied = false;
    } pk;
    const bool pk_on = std::getenv("VPIPE_H3_PROMOTE_INLINE") == nullptr;
    const bool pk_spare =
        std::getenv("VPIPE_H3_NO_PROMOTE_SPARE") == nullptr;
    int pk_deferred = 0, pk_spared = 0;
    // An early return (stop, a GPU error) leaves no half promotion: the
    // block is not kept, its factors go back, nothing was booked.
    struct PendingUndo {
      MetalMiniMaxH3Transformer* m;
      PendingKeep* p;
      ~PendingUndo()
      {
        m->_slot_spare = Block{};
        if (p->layer < 0) { return; }
        if (p->copied) { m->_blocks[(std::size_t)p->layer] = Block{}; }
        m->drop_lora_(p->layer);
      }
    } pk_undo{this, &pk};
    // The rest of a promotion once the block is in _blocks: the keep
    // pass, the fc1 weave, its adapters' factors (unless kept at the
    // wait), the wiring, the booking.
    auto keep_rest = [&](int L, std::size_t nb, std::size_t nl,
                         bool lora_kept) {
      Block& kb = _blocks[(std::size_t)L];
      auto tp = std::chrono::steady_clock::now();
      // What a preloaded block holds, cloned or MOVED: the move brings
      // the fallback's refill sources and per-call pack. A held layout
      // that cannot be built leaves the pack converting per projection,
      // which is still the same values.
      (void)keep_block_(kb);
      // Now that it is KEPT, the fc1 interleave is paid once instead of
      // per forward, so every later step takes the fused FF for this
      // block. The scratch stays wide (it was sized for a streaming run
      // and blocks below this one may still be unfused), so the two
      // paths coexist.
      if (_fuse_ff) { interleave_gu_(kb.fc1); }
      if (sprof) {
        sp_keep_ms += sp_ms(tp);
        tp = std::chrono::steady_clock::now();
      }
      // Its adapters' factors stay with it.
      if (!lora_kept) { keep_lora_(L); }
      if (sprof) {
        sp_klora_ms += sp_ms(tp);
        tp = std::chrono::steady_clock::now();
      }
      // Wired LAST, after every write this block will ever get: mlock
      // pins the pages that exist now, and interleave_gu_ above replaces
      // buffers outright.
      if (_wire.on()) {
        _wire.note_wired(_mc, wire_block_(kb, true) + wire_lora_(L, true),
                         nb);
      }
      if (sprof) {
        sp_wire_ms += sp_ms(tp);
        ++sp_promoted;
      }
      _resid.note_admitted(nb);
      _lora_kept += nl;
      if (_mc->session() != nullptr) {
        const auto mb = _mc->memory_budget();
        _mc->session()->log_debug(fmt(
            "MetalMiniMaxH3Transformer: block {} resident ({} of {}, {} MB, "
            "{} MB wired; {} MB idle, {} MB compressed, {} MB swap, "
            "reserve {} MB)", L, _resid.count(), c.n_layers,
            _resid.bytes() >> 20, _wire.wired_bytes() >> 20,
            mb.free_physical >> 20, mb.compressed >> 20,
            mb.swap_used >> 20, _resid.reserve() >> 20));
      }
    };
    // The pending block out of its slot. A failed copy is simply not a
    // promotion: the forward has already run the block, the next step
    // streams it again, and its factors go back.
    auto pk_copy = [&]() {
      if (pk.layer < 0 || pk.copied) { return; }
      // A test's hook: hold the copy back, so a read issued into the
      // slot before it would land under it.
      if (const char* d = std::getenv("VPIPE_H3_TEST_PROMOTE_DELAY_MS")) {
        std::this_thread::sleep_for(std::chrono::milliseconds(
            std::atoi(d)));
      }
      const auto tp = std::chrono::steady_clock::now();
      Block& kb = _blocks[(std::size_t)pk.layer];
      if (clone_block_(*pk.src, kb, true)) {
        pk.copied = true;
      } else {
        kb = Block{};
        drop_lora_(pk.layer);
        pk = PendingKeep{};
      }
      if (sprof) { sp_clone_ms += sp_ms(tp); }
    };
    // Before a slot is refilled, rebuilt or freed: the pending block out
    // of it, if it is still there rather than in the spare.
    auto pk_free_slot = [&]() {
      if (pk.layer >= 0 && pk.src != &_slot_spare) { pk_copy(); }
    };
    // True when a promotion was pending and is now done.
    auto pk_finish = [&]() {
      pk_copy();
      if (pk.layer < 0) { return false; }
      const PendingKeep p = pk;
      pk = PendingKeep{};
      keep_rest(p.layer, p.nb, p.nl, /*lora_kept=*/true);
      return true;
    };

    // ---- 3. the block stack ------------------------------------------
    // A streaming attention whose cache is ON DISK reads block L's rows
    // while the GPU runs block L - 1, so every block -- resident ones too
    // -- is committed and waited for: that wait is what frees a slot for
    // the next read and hands a clean forward's new rows to their file.
    // THE CONTROLNET'S STREAM (attach_control): a copy of the stack's
    // input whose video rows are the condition's embedding, through
    // before_proj and added to that input -- the reference's control block
    // 0 reads `before_proj(c) + x` with x the main stack's INPUT, which is
    // s.x now, wherever control block 0 runs. Then control block n runs
    // just before main block places[n], and its hint (after_proj of its
    // output, the soundtrack's rows zeroed unless the ControlNet applies
    // to them, times the scale) is added after that main block.
    const bool ctl = in.control != nullptr;
    int ctl_next = 0;
    // SEVERAL controls (a Step's more_controls): stream i its own, the
    // first's _ctl_x; their hints summed into _ctl_hint at each place.
    const int ctl_n = ctl ? 1 + (int)in.more_controls.size() : 0;
    if (ctl && in.more_control_scales.size() != in.more_controls.size()) {
      return fail("a strength each further control");
    }
    auto ctl_stream_x = [&](int i) -> SharedBuffer& {
      return i == 0 ? _ctl_x : _ctl_more_x[(std::size_t)(i - 1)];
    };
    auto ctl_cond = [&](int i) -> const SharedBuffer& {
      return i == 0 ? *in.control : *in.more_controls[(std::size_t)(i - 1)];
    };
    // A step of rows the projections and adds run in: a band's, where the
    // forward is banded (s.nm is one band), else the whole sequence.
    const int ctl_step = band > 0 ? band : seq;
    auto ctl_add = [&](const SharedBuffer& a, std::size_t a_row,
                       const SharedBuffer& b, std::size_t b_row,
                       const SharedBuffer& out, std::size_t o_row,
                       int rows) {
      enc.set_function(_fn_residual);
      for (int e0 = 0; e0 < rows; e0 += elt_h) {
        const int n = std::min(elt_h, rows - e0);
        enc.set_buffer(0, a, (a_row + (std::size_t)e0) * H * 2);
        enc.set_buffer(1, b, (b_row + (std::size_t)e0) * H * 2);
        enc.set_buffer(2, out, (o_row + (std::size_t)e0) * H * 2);
        enc.set_constant(3, n * H);
        enc.dispatch({(unsigned)(n * H), 1, 1}, {256, 1, 1});
      }
    };
    auto ctl_copy = [&](const SharedBuffer& src, std::size_t s_row,
                        const SharedBuffer& dst, std::size_t d_row,
                        int rows) {
      enc.set_function(_fn_copy);
      for (int e0 = 0; e0 < rows; e0 += elt_h) {
        const int n = std::min(elt_h, rows - e0);
        enc.set_buffer(0, src, (s_row + (std::size_t)e0) * H * 2);
        enc.set_buffer(1, dst, (d_row + (std::size_t)e0) * H * 2);
        enc.set_constant(2, 0);
        enc.set_constant(3, n * H);
        enc.dispatch({(unsigned)(n * H), 1, 1}, {256, 1, 1});
      }
    };
    if (ctl) {
      const std::size_t xb = (std::size_t)seq * (std::size_t)H * 2;
      if (_ctl_more_x.size() != (std::size_t)(ctl_n - 1)) {
        _ctl_more_x.resize((std::size_t)(ctl_n - 1));
      }
      // One control holds what control_scratch_bytes(seq, 1) books: a
      // hint apart from a clip of several let go.
      if (ctl_n == 1) { _ctl_tmp = SharedBuffer{}; }
      std::vector<SharedBuffer*> bufs = {&_ctl_x, &_ctl_hint};
      for (auto& b : _ctl_more_x) { bufs.push_back(&b); }
      if (ctl_n > 1) { bufs.push_back(&_ctl_tmp); }
      for (SharedBuffer* b : bufs) {
        if (b->byte_size() < xb) {
          *b = SharedBuffer{};
          *b = _mc->make_shared_buffer(xb);
          if (b->empty()) {
            return fail("no memory for the ControlNet's stream");
          }
        }
      }
      for (int i = 0; i < ctl_n; ++i) {
        SharedBuffer& cx = ctl_stream_x(i);
        ctl_copy(s.x, 0, cx, 0, seq);
        std::size_t vo = 0;
        for (const auto& run : L.video_runs) {
          ctl_copy(ctl_cond(i), vo, cx, (std::size_t)run.start, run.count);
          vo += (std::size_t)run.count;
        }
        for (int r0 = 0; r0 < seq; r0 += ctl_step) {
          const int n = std::min(ctl_step, seq - r0);
          gemm_(enc, cx, (std::size_t)r0 * H, _ctl_before, s.nm, 0, n, H,
                H);
          ctl_add(s.nm, 0, s.x, (std::size_t)r0, cx, (std::size_t)r0, n);
        }
      }
    }
    const bool kv_io = sattn && skv->on_disk();
    for (int Lx = 0; Lx < c.n_layers; ++Lx) {
      // Cooperative stop, checked EVERY block rather than only on the
      // streamed tail. The denoise loop already stops between steps, but
      // a step here is one pass over 50 blocks of a 33B stack -- tens of
      // seconds -- so between-step is not responsive enough for someone
      // who has pressed stop. Per block it lands in about a block.
      //
      // Returning empty is how forward() reports "no velocity": the
      // caller already treats that as a failed/abandoned step and the
      // denoise unwinds. Anything already encoded is dropped with the
      // stream, and the scratch is reused rather than freed, so bailing
      // mid-stack leaks nothing.
      if (_stream_stop && _stream_stop()) {
        if (err != nullptr) { *err = "stopped"; }
        tp_end.why = "the forward stopped";   // and its generation ends
        return {};
      }
      // On the GPU's clock. A resident stack encodes all 50 blocks in
      // milliseconds and then runs for a minute, so an inline report
      // would race to 100% and sit there. See
      // shared/dit-gpu-progress.h.
      // The blocks before this one, credited when the buffer now open
      // retires -- the checkpoint the progress report rides too.
      _flops.flush(stream);
      report_block(stream, _block_progress, Lx, c.n_layers);
      // Pinned prefix (Lx < _pinned) is resident in _blocks; the tail is
      // read from the retained weight set into a loop-local Block and
      // freed when the iteration ends. The whole forward is otherwise ONE
      // deferred stream, so the block's work has to be committed and
      // WAITED FOR before its weights go away -- an encoded GEMM holds
      // the buffer by pointer, not by reference.
      // Resident if it was pinned at load OR promoted by a previous pass;
      // `_blocks` is sized to n_layers in streaming mode and an unfilled
      // slot reads as empty.
      const bool held = Lx < (int)_blocks.size() &&
                        !_blocks[(std::size_t)Lx].qkv.empty();
      const bool streaming = _stream_blocks && !held;
      // A held block commits nothing of its own to hide a promotion
      // under, so the one pending is finished now, as it was before.
      if (!streaming && !kv_io) { pk_finish(); }
      // The per-block allocation, used only when the slots cannot serve
      // this checkpoint. Empty in the ordinary case.
      Block streamed;
      // A STREAMED control block (attach_control's `stream`), read at its
      // use and kept until this iteration's commit has been waited for.
      Block  ctl_streamed;
      Linear ctl_after_streamed;
      const bool ctl_here = ctl &&
                            ctl_next < (int)_ctl_places.size() &&
                            _ctl_places[(std::size_t)ctl_next] == Lx;
      // Declared after `streamed`, so it destroys FIRST: a block that exits
      // between staging its weights for the ANE and the split that joins
      // them must not free what the staging job is still reading.
      // Both tiers: each stages on its own queue.
      struct AneJoin {
        AneFeedForward* a;
        AneFeedForward* q;
        ~AneJoin()
        {
          if (a != nullptr) { a->join(); }
          if (q != nullptr) { q->join(); }
        }
      } ane_join{_ane.get(), _ane_qkv.get()};
      // Whichever destination this block ended up in.
      const Block* bp = nullptr;
      if (streaming) {
        // `with_adaln` false once baked: those tensors are 55% of a
        // block's bytes and nothing reads them any more, so a streaming
        // run stops paying for them on every step. This is the whole
        // point of baking.
        const auto rd0 = sprof ? std::chrono::steady_clock::now()
                               : std::chrono::steady_clock::time_point{};
        // Allocate the slot pair on the first streamed block, and again
        // if `baked` has changed which tensors a block carries since.
        // The first read doubles as the allocation -- load_block_ builds
        // the shapes and fills them, so this costs nothing extra -- and
        // the second slot is cloned from those shapes without bytes.
        // VPIPE_H3_NO_SLOTS forces the per-block allocations back, which
        // is what makes the slot path A/B-able against the thing it
        // replaced -- the two must be the same function, and the only way
        // to show that is to run one forward each way.
        // A RANK's blocks are cuts (tp_linear_), which a slot -- refilled
        // by the checkpoint's tensors whole -- cannot hold: it builds each
        // streamed block afresh, the next one's read still issued under
        // this one's GPU work.
        if (_slots_first) {
          _slots_first = false;
          _slots_off = std::getenv("VPIPE_H3_NO_SLOTS") != nullptr ||
                       _cfg.tp.active();
        }
        if (!_slots_off && (!_slots_ready || _slots_adaln != !baked)) {
          // The pending block out of its slot or the spare before either
          // goes; the spare was built for the old tensor set.
          pk_copy();
          _slot_spare = Block{};
          _slot[0] = Block{};
          _slot[1] = Block{};
          _slot_pair = false;
          if (!load_block_(*_ws, blk_("blocks.", Lx, ""), _slot[0],
                           /*main=*/true, !baked, Retain::Streamed)) {
            return {};
          }
          // The second slot is a durable allocation, so it is asked for
          // on the same terms as any other growth. Refused, this runs
          // single-slot: no prefetch, but still no per-block allocation
          // and no memcpy out of the mapping, which is the larger half.
          // VPIPE_H3_SINGLE_SLOT forces the refusal. Which mode a run
          // takes otherwise depends on LIVE memory, so on a tight box it
          // is not reproducible from outside -- and single-slot is a
          // distinct third path (the pair, this, and no slots at all)
          // that no A/B could reach without a way to ask for it. Read per
          // allocation rather than latched in a static, so a test can put
          // two arms in one process.
          const bool force_single =
              std::getenv("VPIPE_H3_SINGLE_SLOT") != nullptr;
          const auto mbs = _mc->memory_budget();
          _slot_pair = !force_single && mbs.recommended != 0 &&
                       mbs.fits_growth(block_bytes_(_slot[0])) &&
                       clone_block_(_slot[0], _slot[1], false);
          if (!_slot_pair) { _slot[1] = Block{}; }
          _slots_ready = true;
          _slots_adaln = !baked;
          _slot_cur    = 0;
          bp           = &_slot[0];
          if (_mc->session() != nullptr) {
            _mc->session()->log_debug(fmt(
                "MetalMiniMaxH3Transformer: block slots ready ({} x {} MB{})",
                _slot_pair ? 2 : 1, block_bytes_(_slot[0]) >> 20,
                _slot_pair ? "" : ", single -- prefetch off"));
          }
        }
        if (bp == nullptr && _slots_ready && !_slots_off) {
          int use = -1;
          if (pf.layer == Lx && pf.slot >= 0 && pf.fut.valid()) {
            // This block's read was issued under the PREVIOUS block's GPU
            // work, so waiting here costs only the part that did not fit
            // under that window.
            const bool ok = pf.fut.get();
            use      = pf.slot;
            pf.layer = -1;
            pf.slot  = -1;
            // A prefetch that could not serve is not a failed forward:
            // the same refusal on the synchronous path below turns the
            // slots off and falls back, and it means the same thing
            // here. Falling through costs this block a second read and
            // the run its slots -- both of which beat abandoning a step.
            if (!ok) {
              // Said here too, and not only on the synchronous path
              // below. This is the branch that fires FIRST -- a prefetch
              // is issued for the next block before the next block is
              // reached -- so leaving it silent is what turns a
              // checkpoint the slots cannot serve into an unexplained
              // slowdown, which is the one outcome the sticky fallback
              // was meant to avoid.
              _slots_off = true;
              if (_mc->session() != nullptr) {
                _mc->session()->log_debug(fmt(
                    "MetalMiniMaxH3Transformer: block slots cannot serve "
                    "this checkpoint (prefetch of block {}) -- streaming "
                    "per-block allocations, which re-read through the "
                    "shard mapping rather than uncached", Lx));
              }
            }
            else { ++pf_hit; }
          } else {
            // Never the slot an outstanding read is writing into -- and
            // never one a pending promotion has still to copy out of.
            use = pf.slot >= 0 ? (pf.slot ^ 1) : _slot_cur;
            pk_free_slot();
            if (!refill_block_(*_ws, blk_("blocks.", Lx, ""), _slot[use],
                               !baked)) {
              // A dtype or a shape no raw read can place. Sticky, and
              // said once: a fallback that came and went would read as an
              // unexplained slowdown rather than a property of the
              // checkpoint.
              _slots_off = true;
              if (_mc->session() != nullptr) {
                _mc->session()->log_debug(fmt(
                    "MetalMiniMaxH3Transformer: block slots cannot serve "
                    "this checkpoint -- streaming per-block allocations"));
              }
            }
          }
          if (!_slots_off) {
            _slot_cur = use;
            bp        = &_slot[use];
          } else {
            // Hand the slots back. They are a block each and nothing
            // will read them again this run.
            //
            // JOIN FIRST. A prefetch may be in flight into one of these,
            // and freeing a buffer a reader thread is writing into is a
            // use-after-free -- the one way this fallback could turn a
            // recoverable refusal into a crash. Its result is discarded
            // either way: the block is about to be rebuilt from scratch.
            if (pf.fut.valid()) { (void)pf.fut.get(); }
            pf.layer   = -1;
            pf.slot    = -1;
            pk_copy();
            _slot_spare = Block{};
            _slot[0]   = Block{};
            _slot[1]   = Block{};
            _slot_pair = false;
          }
        }
        if (bp == nullptr) {
          // The pre-slot path, unchanged.
          bool have = false;
          if (pf.layer == Lx && pf.slot < 0 && pf.fut.valid()) {
            const bool ok = pf.fut.get();
            pf.layer = -1;
            if (!ok) { return {}; }
            streamed = std::move(pf.blk);
            pf.blk = Block{};
            have = true;
            ++pf_hit;
          }
          if (!have && !load_block_(*_ws, blk_("blocks.", Lx, ""), streamed,
                                    /*main=*/true, !baked,
                                    Retain::Streamed)) {
            return {};
          }
          bp = &streamed;
        }
        if (sprof) {
          sp_read_ms += std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - rd0).count();
          sp_read_bytes += block_bytes_(*bp);
          ++sp_blocks;
        }
      }
      // A live slot's whole-tensor overwrites in place of the block's
      // own projections (bind_sets_), for every path below.
      Block b_set;
      const Block& b = set_block_(
          Lx, streaming ? *bp : _blocks[(std::size_t)Lx], b_set);
      const auto t_ready = std::chrono::steady_clock::now();
      // Its adapters' factors, spilled at load, read in beside it.
      if (streaming && !fill_lora_(Lx)) { return {}; }
      if (sprof && streaming) { sp_fill_ms += sp_ms(t_ready); }
      // The modulation table for this block: [n_t, 6*H*3], which is the
      // same bytes as [n_t*3, 6*H] -- the layout `timestep_index * 3 +
      // tag` addresses. M is the number of DISTINCT timesteps, so this
      // is a very tall, very thin GEMM.
      //
      // Unbaked this reads the block's 260M-parameter AdaLN projection on
      // EVERY denoise step, and those 50 projections are 55% of the 4-bit
      // checkpoint. bake_adaln replaces the GEMM with a slice of a table
      // computed once for the whole schedule -- see its comment for why
      // that is a memory decision rather than a speed one.
      // CONTROL BLOCK ctl_next, ahead of this main block: its own AdaLN
      // over the step's time embedding into s.mod (the main block's
      // modulation is set below, after it), then a main block's
      // arithmetic over the control stream, then its hint.
      if (ctl_here) {
        const int cn = ctl_next;
        if (_ctl_stream &&
            !load_control_block_(*_ctl_ws, cn, ctl_streamed,
                                 ctl_after_streamed, Retain::Streamed)) {
          return fail("control block " + std::to_string(cn) +
                      " did not load");
        }
        const Block& cb =
            _ctl_stream ? ctl_streamed : _ctl_blocks[(std::size_t)cn];
        const Linear& ca =
            _ctl_stream ? ctl_after_streamed : _ctl_after[(std::size_t)cn];
        auto scale_rows = [&](const SharedBuffer& b, float k) {
          enc.set_function(_fn_scale_inplace);
          for (int e0 = 0; e0 < seq; e0 += elt_h) {
            const int n = std::min(elt_h, seq - e0);
            enc.set_buffer(0, b, (std::size_t)e0 * H * 2);
            enc.set_constant(1, n * H);
            enc.set_constant(2, k);
            enc.dispatch({(unsigned)(n * H), 1, 1}, {256, 1, 1});
          }
        };
        // Each control's stream through this control block, its hint
        // (the first's into _ctl_hint, a further one's beside it, scaled
        // and added).
        // The control block's AdaLN over the step's time embedding, once:
        // a block reads s.mod and never writes it.
        mod_buf = &s.mod;
        mod_off = 0;
        gemm_(enc, s.temb, 0, cb.adaln, s.mod, 0, n_t, c.adaln_out(),
              c.time_dim);
        for (int ci = 0; ci < ctl_n; ++ci) {
          SharedBuffer& cx = ctl_stream_x(ci);
          const SharedBuffer& hint = ci == 0 ? _ctl_hint : _ctl_tmp;
          mod_buf = &s.mod;
          mod_off = 0;
          ctl_mode = true;
          if (band > 0) {
            // The banded block reads and writes s.x by name: the control
            // stream in its place for this block.
            std::swap(s.x, cx);
            _route_rows = seq;
            block_banded(cb, Lx);
            _route_rows = 0;
            std::swap(s.x, cx);
          } else {
            block(cb, cx, seq, true, Lx);
          }
          ctl_mode = false;
          for (int r0 = 0; r0 < seq; r0 += ctl_step) {
            const int n = std::min(ctl_step, seq - r0);
            gemm_(enc, cx, (std::size_t)r0 * H, ca, hint,
                  (std::size_t)r0 * H, n, H, H);
          }
          if (ci > 0) {
            const float k = in.more_control_scales[(std::size_t)(ci - 1)];
            if (k != 1.0f) { scale_rows(_ctl_tmp, k); }
            ctl_add(_ctl_hint, 0, _ctl_tmp, 0, _ctl_hint, 0, seq);
          } else if (ctl_n > 1 && in.control_scale != 1.0f) {
            scale_rows(_ctl_hint, in.control_scale);
          }
        }
        // The soundtrack's rows: none unless the ControlNet applies to
        // them -- and never a CONDITION's (a reference soundtrack, a
        // guide's audio: pinned rows, the leading
        // num_condition_audio_rows of audio_indices, which the runs list
        // in order), as a condition's video rows below.
        {
          enc.set_function(_fn_fill_zero);
          int cond_left = L.num_condition_audio_rows;
          for (const auto& run : L.audio_runs) {
            const int cond = std::clamp(cond_left, 0, run.count);
            cond_left -= cond;
            const int zero = _ctl_audio ? cond : run.count;
            for (int e0 = 0; e0 < zero; e0 += elt_h) {
              const int n = std::min(elt_h, zero - e0);
              enc.set_buffer(0, _ctl_hint,
                             (std::size_t)(run.start + e0) * H * 2);
              enc.set_constant(1, (std::uint32_t)(n * H));
              enc.dispatch({(unsigned)(n * H), 1, 1}, {256, 1, 1});
            }
          }
        }
        // No hint on a CONDITION's video rows -- a reference, a keyframe
        // anchor, a guide's pinned frames, every run but the clip's own:
        // a condition stays as given; its rows only steer the control
        // blocks' attention (lay_beside_conditions).
        {
          bool zeroed = false;
          for (const auto& run : L.video_runs) {
            if (run.start == L.video_start) { continue; }
            if (!zeroed) {
              enc.set_function(_fn_fill_zero);
              zeroed = true;
            }
            for (int e0 = 0; e0 < run.count; e0 += elt_h) {
              const int n = std::min(elt_h, run.count - e0);
              enc.set_buffer(0, _ctl_hint,
                             (std::size_t)(run.start + e0) * H * 2);
              enc.set_constant(1, (std::uint32_t)(n * H));
              enc.dispatch({(unsigned)(n * H), 1, 1}, {256, 1, 1});
            }
          }
        }
        // One control: its strength after the rows' zeroing, as it
        // always ran (several: each scaled before the sum).
        if (ctl_n == 1 && in.control_scale != 1.0f) {
          scale_rows(_ctl_hint, in.control_scale);
        }
        // The Neural Engine's split times its block's own work: the
        // control block's is drained first.
        if (ane_on || qkv_on) {
          enc.end();
          _flops.flush(stream);
          stream.commit().wait();
          enc = stream.begin_compute();
          mark = std::chrono::steady_clock::now();
        }
        psplit(t_elt);
      }
      const LoraStack ada_lo =
          lora_stack_(/*refiner=*/false, Lx, &BlockLora::adaln);
      const bool curved = curve_live_(Lx);
      if (baked && !c.pruned()) {
        const std::size_t row0 =
            (std::size_t)_adaln_row0[(std::size_t)in.schedule_index] *
            (std::size_t)c.adaln_out();
        if (ada_lo.empty() && !curved) {
          // Nothing to add: point the modulation kernels straight at
          // this step's rows. No GEMM, no copy, no scratch.
          mod_buf = &_adaln_tab[(std::size_t)Lx];
          mod_off = row0;
        } else {
          // An adapted AdaLN still has to be ADDED to something
          // writable, so the slice is copied into the scratch first.
          // That copy is 580 KB against the 258 MB projection it
          // replaced, and it is what keeps `lora_scale` live: the
          // adapter is applied per forward rather than baked in.
          mod_buf = &s.mod;
          mod_off = 0;
          const int n_el = n_t * c.adaln_out();
          enc.set_function(_fn_copy);
          enc.set_buffer(0, _adaln_tab[(std::size_t)Lx], row0 * 2);
          enc.set_buffer(1, s.mod);
          enc.set_constant(2, 0);
          enc.set_constant(3, n_el);
          enc.dispatch({(unsigned)n_el, 1, 1}, {256, 1, 1});
          lora_apply_(enc, s.temb, 0, ada_lo, s.mod, 0, n_t, c.adaln_out(),
                      c.time_dim);
          if (curved) { curve_apply_(enc, Lx, s.mod, n_t); }
        }
      } else {
        mod_buf = &s.mod;
        mod_off = 0;
        if (c.pruned()) {
          // Baked, a pruned DiT's tables are the rows an adapted
          // embedding leaves off the curve, added in the projection.
          pruned_mod_(enc, _padaln[(std::size_t)Lx], Lx, s.mod, n_t,
                      c.adaln_out(),
                      baked ? &_adaln_tab[(std::size_t)Lx] : nullptr,
                      brow * (std::size_t)c.adaln_out() * 2);
        } else {
          gemm_(enc, s.temb, 0, b.adaln, s.mod, 0, n_t, c.adaln_out(),
                c.time_dim);
        }
        lora_apply_(enc, s.temb, 0, ada_lo, s.mod, 0, n_t, c.adaln_out(),
                    c.time_dim);
        if (curved) { curve_apply_(enc, Lx, s.mod, n_t); }
      }
      psplit(t_adaln);
      // The modulation VALUES, per modality tag. s.mod is [n_t*3, 6*H]
      // with row = timestep_index*3 + tag, so the three tags are three
      // slices of ONE tensor and comparing them needs no reference: if
      // tag 1's scale/shift dwarf tag 0's, the text rows' 460x blow-up
      // is coming from the numbers, not from the addressing.
      if (xprobe && Lx == 0 && _mc->session() != nullptr) {
        enc.end();
        _flops.flush(stream);
        stream.commit().wait();
        const auto* m = static_cast<const std::uint16_t*>(s.mod.contents());
        for (int tag = 0; tag < h3::kModalityNum; ++tag) {
          const std::size_t row = (std::size_t)tag;   // timestep 0
          double sh = 0.0, sc = 0.0, ga = 0.0;
          double shx = 0.0, scx = 0.0, gax = 0.0;
          for (int k = 0; k < H; ++k) {
            auto rd = [&](int off) {
              const std::uint32_t u =
                  (std::uint32_t)m[row * (6 * H) + off + k] << 16;
              float v; std::memcpy(&v, &u, 4); return (double)v;
            };
            const double a = rd(0), b2 = rd(H), g = rd(2 * H);
            sh += a * a; sc += b2 * b2; ga += g * g;
            shx = std::max(shx, std::fabs(a));
            scx = std::max(scx, std::fabs(b2));
            gax = std::max(gax, std::fabs(g));
          }
          _mc->session()->info(fmt(
              "h3-modprobe tag {} ({})  shift rms {:.4f} max {:.4f}  "
              "scale rms {:.4f} max {:.4f}  gate rms {:.4f} max {:.4f}",
              tag, tag == 0 ? "video" : (tag == 1 ? "text" : "audio"),
              std::sqrt(sh / H), shx, std::sqrt(sc / H), scx,
              std::sqrt(ga / H), gax));
        }
        // The same stream: a fresh one is a new queue, and its first
        // commit costs ~1-1.9 ms against ~0.25 reused (gemm_i8.a_fresh_
        // stream_per_commit_costs).
        enc = stream.begin_compute();
        mark = std::chrono::steady_clock::now();
      }
      // Block Lx+1's read, issued under GPU work already in flight: at the
      // end of this block, or earlier from the ANE split, which commits the
      // attention mid-block. A no-op while a read is outstanding.
      auto issue_prefetch = [&]() {
        // The read goes into the other slot -- the one a pending
        // promotion is still to be copied out of, unless it moved to the
        // spare.
        pk_free_slot();
        if (pf_on && pf.layer < 0) {
          const int nxt = pf_next(Lx + 1);
          const bool slots = _slots_ready && !_slots_off && _slot_pair;
          // In slot mode the destination is memory this model ALREADY
          // holds, so there is no growth to gate -- the budget question
          // was asked once, when the second slot was allocated. The gate
          // stays on the fallback path, where a prefetch really does put
          // a second block's worth of buffers in the air.
          //
          // That also removes the reason a prefetch used to come and go
          // between blocks: the gate consults system-wide paging, which
          // moves under a streaming run, so on a tight box it would serve
          // some blocks and not others and the GPU would idle on exactly
          // the ones it refused.
          bool room = slots;
          if (!slots) {
            // SINGLE-SLOT ISSUES NOTHING. The fallback destination is
            // only ever CONSUMED by the pre-slot path below, which runs
            // when the slots are not ready; the slot consumption branch
            // requires pf.slot >= 0. So a fallback read issued while one
            // live slot is serving the stack is picked up by nobody:
            // pf.layer stays set, which refuses every later prefetch, and
            // pf.blk holds a whole block for the rest of the forward.
            //
            // MEASURED before this, on a 4-block stack: the pair reports
            // 3 of 3 reads hit and slots-off 3 of 3, while single-slot
            // reported 0 of 1 -- one read paid for and discarded, then no
            // prefetch at all. Both wrongs land on the run that refused
            // the second slot because memory was tight, which is the last
            // run that can afford a block of dead buffers.
            //
            // Not issuing is what the mode's own log line already claims
            // ("single -- prefetch off") and is strictly better than the
            // behaviour it replaces: the same absent overlap, minus the
            // wasted read and minus the block. Teaching the consumption
            // path to take a fallback read while the slots are live would
            // be better still, and is a separate change -- it puts a
            // second block in the air, which is the growth the budget
            // just refused.
            room = false;
            if (!_slots_ready || _slots_off) {
              const auto mbp = _mc->memory_budget();
              room = mbp.recommended != 0 &&
                     mbp.fits_growth(block_bytes_(*bp));
            }
          }
          if (nxt >= 0 && room) {
            pf.layer = nxt;
            pf.slot  = slots ? (_slot_cur ^ 1) : -1;
            ++pf_started;
            const int dst = pf.slot;
            pf.fut = std::async(
                std::launch::async, [this, &pf, nxt, baked, dst]() {
                  return dst >= 0
                             ? refill_block_(*_ws, blk_("blocks.", nxt, ""),
                                             _slot[dst], !baked)
                             : load_block_(*_ws, blk_("blocks.", nxt, ""),
                                           pf.blk, /*main=*/true, !baked,
                                           Retain::Streamed);
                });
          }
        }
      };
      ane_on_commit = streaming ? std::function<void()>(issue_prefetch)
                                : std::function<void()>();
      // A split rank's first sum issues them -- a band's, or an unbanded
      // block's first drained exchange; the calls at the block's commit
      // below then find nothing left to do. Off with
      // VPIPE_H3_TP_LATE_PREFETCH=1 (the A/B: at the block's commit).
      if (streaming && c.tp.active() && !tp_late_prefetch) {
        tp_on_commit = [&]() {
          issue_prefetch();
          if (pk_finish()) { ++pk_deferred; }
        };
      }
      if (kv_io) {
        std::string kerr;
        if (!skv->acquire(Lx, &kerr)) { return fail(kerr); }
      }
      if (tap != nullptr) {
        const std::size_t RH = (std::size_t)seq * H;
        const std::size_t MT = (std::size_t)n_t * c.adaln_out();
        tap_copy(s.x, 0, tap->ckpt, (std::size_t)Lx * RH, RH);
        tap_copy(*mod_buf, mod_off, tap->mods, (std::size_t)Lx * MT, MT);
      }
      bprobe = xprobe && Lx == 0;
      trip_blk = Lx;
      if (tap != nullptr && tap->run_block) {
        // The trainer's own block forward, keeping its activations
        // (recompute: never): the whole sequence, as its backward reads.
        if (!tap->run_block(stream, enc, Lx, b, s.x, seq)) {
          return fail("block " + std::to_string(Lx) + "'s training forward "
                      "did not encode");
        }
      } else if (band > 0) {
        _route_rows = seq;
        block_banded(b, Lx);
        _route_rows = 0;
      } else {
        block(b, s.x, seq, true, Lx);
      }
      ane_on_commit = nullptr;
      tp_on_commit = nullptr;
      // This main block's hint (its control block ran above).
      if (ctl_here) {
        ctl_add(s.x, 0, _ctl_hint, 0, s.x, 0, seq);
        ++ctl_next;
      }
      if (!vdn_err.empty()) { return fail(vdn_err); }
      if (!sol_err.empty()) { return fail(sol_err); }
      if (!tp_err.empty()) { return fail(tp_err); }
      bprobe = false;
      if (Lx == 0 || Lx == 3 || Lx == 24 || Lx == c.n_layers - 1) {
        xdump(("after block " + std::to_string(Lx)).c_str());
      }
      // NO BARRIER HERE ANY MORE. A resident stack used to commit and
      // re-encode per block whenever a bar was attached, purely so the
      // per-block report was paced by something real. report_block()
      // above does that from a completion handler instead, which costs
      // no commit, no re-encode and no pipeline bubble -- so a watched
      // run and an unwatched one now encode identically.
      //
      // What goes with it is a GPU error being attributed to the block
      // that caused it. The terminal commit still REPORTS the failure,
      // it just cannot name the block any more -- and it never could on
      // an unwatched run, so this drops a diagnostic that was only
      // present when a bar happened to be attached rather than one
      // anything relied on.
      // A streamed control block's weights are held until this wait too.
      const bool ctl_wait = ctl_here && _ctl_stream;
      if (streaming || kv_io || ctl_wait) {
        enc.end();
        // This block's FLOPs ride the buffer committed below, which it
        // waits on: flushed at the next block's start they would land on
        // the next block's buffer and be credited a block late.
        _flops.flush(stream);
        std::string blk_err;
        // Taken unconditionally: the query-tile probe charges this block's
        // wall time to whichever tile it ran, and one clock read per block is
        // nothing beside the block.
        const auto gp0 = std::chrono::steady_clock::now();
        if (sprof && streaming) {
          sp_enc_ms += std::chrono::duration<double, std::milli>(
              gp0 - t_ready).count();
        }
        metal_compute::CommandStream::Fence fence = stream.commit();
        // The cache's next block, into the slot block Lx - 1 used.
        if (kv_io) { skv->prefetch(Lx + 1); }
        // Between the commit and the wait is the whole opportunity: the
        // GPU is busy with block Lx and this thread has nothing to do.
        //
        // Gated on the SAME budget question growth asks, because on a
        // box that fits one block the failure mode is not slowness but
        // thrash: a second live block tips the machine into the
        // compressor, the prefetched pages are evicted before the GPU
        // reads them, and a hidden read becomes read + compress +
        // decompress. Asked per block and never queued, so the moment it
        // stops being affordable the next iteration is serial again.
        if (streaming) { issue_prefetch(); }
        // The block before this one, kept under this one's GPU work (its
        // copy already made, if a read was issued into its slot).
        if (pk_finish()) { ++pk_deferred; }
        if (!fence.wait_ok(&blk_err)) {
          return fail("streamed block " + std::to_string(Lx) + ": " +
                      (blk_err.empty() ? std::string("GPU error") : blk_err));
        }
        if (kv_io) { skv->layer_done(Lx); }
        const double blk_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - gp0).count();
        if (sprof && streaming) { sp_gpu_ms += blk_ms; }
        if (streaming) { note_attn_tile_(blk_ms); }
        // The same stream: a fresh one is a new queue, and its first
        // commit costs ~1-1.9 ms against ~0.25 reused (gemm_i8.a_fresh_
        // stream_per_commit_costs).
        enc = stream.begin_compute();
        mark = std::chrono::steady_clock::now();
      }
      if (streaming) {
        // The VDN branch follows the DiT, and HERE is the only place it
        // can: the commit above has been waited for, so nothing encoded
        // still points at this block's branch buffers. On the resident
        // path there is no such point -- the whole forward is one
        // deferred stream -- which is why this sits inside `streaming`
        // and not at the end of the block lambda.
        if (vdn_on && _vdn->stream_blocks()) {
          _vdn->release_block(Lx);
        }
        // The commit above has been WAITED for, so nothing encoded still
        // points at this block's buffers -- which is exactly why the
        // promotion happens here and not at the top of the iteration.
        // Keeping it costs nothing extra: the bytes are already resident,
        // and the alternative is dropping them and re-reading the same
        // block from disk on the next of 30-odd steps.
        if (Lx < (int)_blocks.size()) {
          // KEPT bytes, not the slot's: a promotion drops a streamed
          // layout's refill sources and converts a held w4 layout -- and
          // brings the block's spilled adapter factors back (keep_lora_
          // below; ~124 MB a block of the Open-H3-Regenerate merge).
          const std::size_t nl = lora_layer_bytes_(Lx);
          const std::size_t nb = kept_block_bytes_(*bp) + nl;
          // Past the wire budget there is nothing to gain: the block
          // would be kept unprotected, the compressor would take it (it
          // is the coldest memory in the process), and the next walk
          // would shed a block and ratchet the ceiling over the whole
          // resident set. Better not to hold it at all.
          const bool wirable = _wire.wirable(nb);
          if (wirable && _resid.admit(_mc, nb)) {
            // Out of a SLOT the block has to be copied -- the slot is the
            // streamer's own destination and the next read needs it back.
            // A move would hand it away and leave the stream writing into
            // the resident set. Paid at most once per block for a whole
            // run, against the per-step read it retires -- and under the
            // NEXT block's GPU work (PendingKeep above), its factors kept
            // now, while the streamed set still holds them.
            //
            // The fallback path owns its block outright, so it still
            // moves, here.
            if (bp != &streamed && pk_on) {
              pk_finish();   // none is pending: this block's commit ran it
              const auto tp = std::chrono::steady_clock::now();
              keep_lora_(Lx);
              if (sprof) { sp_klora_ms += sp_ms(tp); }
              Block& slot = _slot[bp == &_slot[0] ? 0 : 1];
              // Into the spare, and the slot takes the spare's buffers --
              // the same tensors, which the next read refills.
              bool spared = false;
              if (pk_spare && _slot_spare.qkv.empty()) {
                const auto mbs = _mc->memory_budget();
                if (mbs.recommended != 0 &&
                    mbs.fits_growth(block_bytes_(slot))) {
                  (void)clone_block_(slot, _slot_spare, false);
                }
              }
              if (pk_spare && !_slot_spare.qkv.empty()) {
                std::swap(slot, _slot_spare);
                spared = true;
                ++pk_spared;
              }
              pk.layer = Lx;
              pk.src = spared ? &_slot_spare : &slot;
              pk.nb = nb;
              pk.nl = nl;
              pk.copied = false;
            } else {
              bool kept = true;
              const auto tp = std::chrono::steady_clock::now();
              if (bp == &streamed) {
                _blocks[(std::size_t)Lx] = std::move(streamed);
              } else {
                kept = clone_block_(*bp, _blocks[(std::size_t)Lx], true);
                if (!kept) { _blocks[(std::size_t)Lx] = Block{}; }
              }
              if (sprof) { sp_clone_ms += sp_ms(tp); }
              // A failed copy is simply not a promotion: the slot still
              // holds the block, the forward has already run it, and the
              // next step streams it again. Nothing is booked.
              if (kept) { keep_rest(Lx, nb, nl, /*lora_kept=*/false); }
            }
          }
        }
      }
    }
    // The last block's promotion has no block after it to hide under.
    pk_finish();
    _slot_spare = Block{};

    // Every read and write of the cache's files, joined: a clean
    // forward's chunk is whole on disk before finish_commit names it.
    if (kv_io) {
      std::string kerr;
      if (!skv->end_forward(&kerr)) { return fail(kerr); }
      if (_mc->session() != nullptr) {
        const minimax_h3::StreamKv::IoStats io = skv->io_stats();
        _mc->session()->log_debug(fmt(
            "MetalMiniMaxH3Transformer: stream K/V from disk -- {} rows, "
            "{} MB read, {} MB written, {:.0f} ms waited for reads",
            s_rows, io.read >> 20, io.written >> 20, io.wait_ms));
      }
    }

    if (sprof && sp_blocks > 0 && _mc->session() != nullptr) {
      const double tot = sp_read_ms + sp_gpu_ms;
      const double sp_alloc_ms =
        (_ws ? _ws->stats().streamed_alloc_ms : 0.0) - sp_alloc0;
    const double sp_fetch_ms =
        (_ws ? _ws->stats().streamed_fetch_ms : 0.0) - sp_fetch0;
    const double gbs = sp_read_ms > 0.0
          ? (double)sp_read_bytes / (sp_read_ms / 1000.0) / 1e9 : 0.0;
      _mc->session()->log_normal(fmt(
          "MetalMiniMaxH3Transformer: streamed {} of {} blocks -- read "
          "{:.0f} ms ({} MB at {:.2f} GB/s, {:.1f} ms/block), gpu {:.0f} ms "
          "({:.0f} ms/block); prefetch {}/{} hit, a perfect one hides at "
          "most {:.1f}% of "
          "this pass [read = {:.0f} ms alloc + {:.0f} ms fetch at {:.2f} GB/s]", sp_blocks, c.n_layers, sp_read_ms,
          sp_read_bytes >> 20, gbs, sp_read_ms / (double)sp_blocks,
          sp_gpu_ms, sp_gpu_ms / (double)sp_blocks,
          pf_hit, pf_started,
          tot > 0.0 ? 100.0 * sp_read_ms / tot : 0.0,
        sp_alloc_ms, sp_fetch_ms,
        sp_fetch_ms > 0.0
            ? (double)sp_read_bytes / (sp_fetch_ms / 1000.0) / 1e9
            : 0.0));
      // The host work the GPU waits for between streamed blocks.
      _mc->session()->log_normal(fmt(
          "MetalMiniMaxH3Transformer: host between streamed blocks -- "
          "encode {:.0f} ms, adapter factors read {:.0f} ms; {} promoted: "
          "copy {:.0f} ms, keep {:.0f} ms, adapter factors {:.0f} ms, "
          "wire {:.0f} ms", sp_enc_ms - sp_fill_ms, sp_fill_ms, sp_promoted,
          sp_clone_ms, sp_keep_ms, sp_klora_ms, sp_wire_ms));
    }

    // What the prefetch actually managed this pass, kept so a test can
    // see it: `started` counts reads issued, `hit` counts reads a block
    // consumed. Any gap is work paid for and thrown away, and -- on the
    // fallback destination -- a block's worth of buffers left live for
    // the rest of the forward.
    _pf_started = pf_started;
    _pf_hit     = pf_hit;
    _promote_deferred = pk_deferred;
    _promote_spared = pk_spared;
    // THE FIRE-AND-FORGET TALLY. The encoder splits every 50 dispatches
    // and commits those buffers without waiting, so nothing else is in a
    // position to see one fail; a completion handler latches it and
    // Fence::wait_ok reports it. This says whether that machinery is
    // LIVE. A zero error count next to a zero completed count means
    // nobody was watching; next to a large completed count it means
    // nothing failed, and those are opposite conclusions from the same
    // silence.
    if (_mc->session() != nullptr) {
      unsigned long long ff_done = 0, ff_bad = 0;
      CommandStream::fire_and_forget_stats(&ff_done, &ff_bad);
      _mc->session()->log_debug(fmt(
          "[h3-dit] fire-and-forget command buffers: {} completed, {} in "
          "error (process total)", ff_done, ff_bad));
    }

    // ---- 4. the shared output norm and the two heads ------------------
    // A streaming COMMIT wanted the blocks' keys and values, which the
    // attention has already written into the cache; it has no velocity.
    if (!stream_commit) {
    const SharedBuffer* fmod_buf = &s.fmod;
    std::size_t fmod_off = 0;
    const LoraStack fin_lo = lora_stack_final_();
    if (baked && !c.pruned()) {
      const std::size_t row0 =
          (std::size_t)_adaln_row0[(std::size_t)in.schedule_index] *
          (std::size_t)(2 * H);
      if (fin_lo.empty()) {
        fmod_buf = &_final_adaln_tab;
        fmod_off = row0;
      } else {
        const int n_el = n_t * 2 * H;
        enc.set_function(_fn_copy);
        enc.set_buffer(0, _final_adaln_tab, row0 * 2);
        enc.set_buffer(1, s.fmod);
        enc.set_constant(2, 0);
        enc.set_constant(3, n_el);
        enc.dispatch({(unsigned)n_el, 1, 1}, {256, 1, 1});
        lora_apply_(enc, s.temb, 0, fin_lo, s.fmod, 0, n_t, 2 * H,
                    c.time_dim);
      }
    } else {
      if (c.pruned()) {
        pruned_mod_(enc, _final_padaln, -1, s.fmod, n_t, 2 * H,
                    baked ? &_final_adaln_tab : nullptr,
                    brow * (std::size_t)(2 * H) * 2);
      } else {
        gemm_(enc, s.temb, 0, _final_adaln, s.fmod, 0, n_t, 2 * H,
              c.time_dim);
      }
      lora_apply_(enc, s.temb, 0, fin_lo, s.fmod, 0, n_t, 2 * H,
                  c.time_dim);
    }
    // The final modulation is indexed by the bare TIMESTEP index, not by
    // the AdaLN index: this norm is modality-independent. Its two halves
    // are shift then scale, the order the Wan and LTX output layers use.
    //
    // IN ROW BANDS, whatever the blocks ran: the norm and the modulation
    // are per row, and one pass over a long sequence's [seq, H] counts
    // past 2^31 elements (the modulation's int total: 399,457 rows, a
    // 2560 x 1440 refine past ~379 frames) and 2^32 (a grid's threads),
    // past which the rows were modulated from the wrong channels, and
    // then not at all.
    if (tap != nullptr) {
      tap_copy(s.x, 0, tap->final_hidden, 0, (std::size_t)seq * H);
      tap_copy(*fmod_buf, fmod_off, tap->fmod, 0, (std::size_t)n_t * 2 * H);
    }
    for (int r0 = 0; r0 < seq; r0 += kBandRows) {
      const int n = std::min(kBandRows, seq - r0);
      const std::size_t e0 = (std::size_t)r0 * H;
      rms(s.x, e0, set_final_norm_(), s.proj, e0, n, H, c.final_norm_eps);
      enc.set_function(_fn_modulate);
      enc.set_buffer(0, s.proj, e0 * 2);
      enc.set_buffer(1, *fmod_buf, fmod_off * 2);
      enc.set_buffer(2, s.tstep_idx, (std::size_t)r0 * sizeof(int));
      enc.set_buffer(3, s.proj, e0 * 2);
      enc.set_constant(4, H);
      enc.set_constant(5, 2 * H);
      enc.set_constant(6, H);
      enc.set_constant(7, 0);
      enc.set_constant(8, n * H);
      enc.dispatch({(unsigned)(n * H), 1, 1}, {256, 1, 1});
    }
    // The inverse gather, run by run, so the velocity comes back in the
    // same row order the caller handed the latents in.
    {
      // A per-step head (set_step_heads) in place of the checkpoint's
      // own when the step names one.
      const Linear& vout =
          in.out_head >= 0 ? _step_out[(std::size_t)in.out_head]
                           : set_video_out_();
      // AnyFlow 2.0's curvature heads: the step's folded LoRA on each
      // head (set_basis_steps), added after its GEMM.
      // A plain head LoRA on every forward.
      LoraStack vb;
      for (const LoraSlot& sl : _lora) {
        const std::size_t base =
            _lora_scratch_rows * (std::size_t)sl.rank_prefix;
        if (!sl.head_video.empty() && sl.scale != 0.0f) {
          vb.add(sl.head_video, sl.scale, base);
        }
        if (in.basis_step >= 0 &&
            (std::size_t)in.basis_step < sl.basis_video.step.size()) {
          vb.add(sl.basis_video.step[(std::size_t)in.basis_step], sl.scale,
                 base);
        }
      }
      std::size_t dst = 0;
      for (const h3::RowRun& r : L.video_runs) {
        if (r.count > 0) {
          gemm_(enc, s.proj, (std::size_t)r.start * H, vout, out.video,
                dst * VPE, r.count, VPE, H);
          lora_apply_rows_(enc, s.proj, (std::size_t)r.start * H, vb,
                           out.video, dst * VPE, r.count, VPE, H);
        }
        dst += (std::size_t)r.count;
      }
    }
    if (n_audio > 0) {
      LoraStack ab;
      for (const LoraSlot& sl : _lora) {
        const std::size_t base =
            _lora_scratch_rows * (std::size_t)sl.rank_prefix;
        if (!sl.head_audio.empty() && sl.scale != 0.0f) {
          ab.add(sl.head_audio, sl.scale, base);
        }
        if (in.basis_step >= 0 &&
            (std::size_t)in.basis_step < sl.basis_audio.step.size()) {
          ab.add(sl.basis_audio.step[(std::size_t)in.basis_step], sl.scale,
                 base);
        }
      }
      std::size_t dst = 0;
      for (const h3::RowRun& r : L.audio_runs) {
        if (r.count > 0) {
          gemm_(enc, s.proj, (std::size_t)r.start * H, set_audio_out_(),
                out.audio, dst * AC, r.count, AC, H);
          lora_apply_rows_(enc, s.proj, (std::size_t)r.start * H, ab,
                           out.audio, dst * AC, r.count, AC, H);
        }
        dst += (std::size_t)r.count;
      }
    }
    // DWD: the video rows' features, gathered as the velocity is: the
    // last block's hidden states, LayerNormed without an affine, then
    // (1 + scale) x + shift at each row's timestep -- in row bands, the
    // modulation's int total as the final norm's.
    if (in.dwd_features) {
      std::size_t nv = 0;
      for (const h3::RowRun& r : L.video_runs) { nv += (std::size_t)r.count; }
      out.features = _mc->make_shared_buffer(std::max<std::size_t>(nv, 1) *
                                             (std::size_t)H * 2);
      if (out.features.empty()) { return fail("DWD features allocation"); }
      std::size_t dst = 0;
      for (const h3::RowRun& r : L.video_runs) {
        for (int r0 = 0; r0 < r.count; r0 += kBandRows) {
          const int n = std::min(kBandRows, r.count - r0);
          const std::size_t so = ((std::size_t)r.start + r0) * H;
          const std::size_t dof = (dst + (std::size_t)r0) * H;
          enc.set_function(_fn_ln_plain);
          enc.set_buffer(0, s.x, so * 2);
          enc.set_buffer(1, out.features, dof * 2);
          enc.set_constant(2, H);
          enc.set_constant(3, c.final_norm_eps);
          enc.dispatch({256, (unsigned)n, 1}, {256, 1, 1});
          enc.set_function(_fn_modulate);
          enc.set_buffer(0, out.features, dof * 2);
          enc.set_buffer(1, _dwd_mod);
          enc.set_buffer(2, s.tstep_idx,
                         ((std::size_t)r.start + r0) * sizeof(int));
          enc.set_buffer(3, out.features, dof * 2);
          enc.set_constant(4, H);
          enc.set_constant(5, 2 * H);
          enc.set_constant(6, 0);
          enc.set_constant(7, H);
          enc.set_constant(8, n * H);
          enc.dispatch({(unsigned)(n * H), 1, 1}, {256, 1, 1});
        }
        dst += (std::size_t)r.count;
      }
    }
    }   // !stream_commit
    psplit(t_final);
  }
  std::string gpu_err;
  const bool trip_on = !_nan_report.empty() &&
                       std::getenv("VPIPE_H3_NAN_TRIP") != nullptr;
  _flops.flush(stream);
  if (!stream.commit().wait_ok(&gpu_err)) {
    return fail(gpu_err.empty() ? std::string("MiniMax-H3 DiT forward failed")
                                : gpu_err);
  }
  tp_end.finished = true;
  // A rank's exchanges, all answered by now: one that failed released
  // the GPU's waits and left wrong sums behind it.
  if (_tp_pipe != nullptr) {
    if (_tp_pipe->failed()) {
      return fail("tensor parallel: " + _tp_pipe->error());
    }
    const TpOverlap::Stats ts = _tp_pipe->take_stats();
    if (_mc->session() != nullptr && ts.exchanges > 0) {
      _mc->session()->log_debug(fmt(
          "[h3-dit] tensor parallel: {} exchanges, {:.1f} MB, link {:.1f} "
          "ms, waiting for the GPU {:.1f} ms, forward {:.1f} ms",
          ts.exchanges, (double)ts.bytes / 1e6, ts.link_ms, ts.idle_ms,
          std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - t_begin).count()));
    }
  }
  // Every routed layer has run, so Sol's count is this forward's whole.
  // (The log at the next forward's start reads the same count.)
  if (_sol) {
    _sol_late += _sol_flops.finish(sol_kept_now_());
  }
  // An FP8 weight that could not be widened left its projection
  // unwritten: the forward ran and its output is not the model's.
  if (_fp8_failed) {
    _fp8_failed = false;
    return fail("an FP8 weight could not be widened for its GEMM (dequant "
                "scratch allocation or buffer size); the forward is void");
  }
  // THE TRIPWIRE'S VERDICT, read once now that everything has completed.
  // Names the block and the op that first held a non-finite value, the
  // element, and how many there were -- one element or a region, which
  // are different bugs.
  if (trip_on && _mc->session() != nullptr) {
    const auto* r = static_cast<const unsigned*>(_nan_report.contents());
    if (r != nullptr && r[0] != 0) {
      static const char* kOp[] = {"n1", "?1", "qkv", "attn_out", "o_proj",
                                  "x_after_attn", "fc1", "swiglu", "fc2",
                                  "x_after_ff", "?", "?", "?", "?", "?", "?"};
      const unsigned blk = r[1] / 16, op = r[1] % 16;
      const std::uint32_t bits = (std::uint32_t)r[3] << 16;
      float v;
      std::memcpy(&v, &bits, 4);
      _mc->session()->warn(fmt(
          // "first" is whichever thread won the claim, not the lowest
          // index -- and the count is the RUNNING TOTAL over every
          // tripwire in this forward, not this tensor's. Both were
          // mislabelled in the first cut and both invite wrong readings:
          // an arbitrary index reads as a position, and a total reads as
          // a density.
          "h3-nan-trip: earliest CLAIMED non-finite at block {} op '{}' -- "
          "element {} (raw 0x{:04x} = {}); {} non-finite seen so far this "
          "forward, across all checks",
          blk, kOp[op], r[2], r[3], (double)v, r[4]));
      // EVERY call site that saw one, in block/op order. Where the count
      // is small the fault is localised and its inputs are worth
      // capturing; where it is the whole tensor it is already
      // propagation and the site upstream of it is the interesting one.
      for (unsigned t = 0; t < 1008u; ++t) {
        const unsigned c = r[16 + t];
        if (c == 0) { continue; }
        _mc->session()->warn(fmt(
            "h3-nan-trip:   block {:2} op '{}' -- {} non-finite", t / 16,
            kOp[t % 16], c));
      }
    } else {
      _mc->session()->log_debug(fmt("h3-nan-trip: no non-finite anywhere"));
    }
  }

  if (prof && _mc->session() != nullptr) {
    const double tot = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_begin).count();
    const double NL = (double)c.n_layers;
    auto rate = [](double flops, double ms) {
      return ms > 0.0 ? flops / (ms * 1e6) : 0.0;
    };
    const double f_qkv = NL * 2.0 * (double)seq * 3.0 * I * H;
    const double f_op  = NL * 2.0 * (double)seq * H * I;
    const double f_ff  = NL * 2.0 * (double)seq * H * (2.0 * FF + FF);
    const double f_ada = NL * 2.0 * (double)n_t * c.adaln_out() * c.time_dim;
    // Attention is QK^T + AV, both [seq, seq] x inner, and this model
    // masks NOTHING -- one packed sequence attending to itself -- so
    // there is no halving. Reported as a RATE because the share alone
    // cannot distinguish "attention is expensive here because it is
    // quadratic" from "the attention kernel is slow", and at this
    // sequence length those call for completely different work.
    const double f_attn = NL * 4.0 * (double)seq * (double)seq * I;
    _mc->session()->info(fmt(
        "[h3-dit] {} rows ({} text + {} cond + {} audio + {} video), "
        "{} blocks, {} timesteps, {:.0f} ms total\n"
        "  input+refiner {:8.1f} ms   adaln {:8.1f} ms ({:6.0f} GF/s)\n"
        "  qkv   {:8.1f} ms ({:6.0f} GF/s)   o-proj {:8.1f} ms "
        "({:6.0f} GF/s)\n"
        "  ff    {:8.1f} ms ({:6.0f} GF/s)   attn   {:8.1f} ms "
        "({:6.0f} GF/s, {})\n"
        "  prep  {:8.1f} ms   elt {:8.1f} ms   final {:8.1f} ms\n"
        "  vdn   {:8.1f} ms ({}), weights {:8.1f} ms, "
        "softmax gate {:8.1f} ms",
        seq, n_text, n_cond, n_audio, L.num_video_rows, c.n_layers, n_t, tot,
        t_in, t_adaln, rate(f_ada, t_adaln),
        t_qkv, rate(f_qkv, t_qkv), t_oproj, rate(f_op, t_oproj),
        t_ff, rate(f_ff, t_ff), t_attn, rate(f_attn, t_attn),
        // WHICH attention actually ran, because the three are different
        // functions and not three speeds of one. A profile that says
        // "steel flash" for a windowed run reads as the dense kernel.
        !vdn_linear
            ? (use_steel ? "steel flash" : "SCALAR sdpa")
            : (spans_ok ? "steel flash, WINDOWED (block-sparse)"
                        : "SCALAR sdpa_spans, windowed"),
        t_prep, t_elt, t_final,
        // The linear branch: its features, statistics, solve, scan,
        // gather and readout, plus the to_out_linear projection. Zero
        // when no branch is attached, and zero under full cover, where
        // the window reaches every frame and the linear half is
        // correctly off.
        t_vdn,
        !_vdn ? "no branch attached"
              : (_vdn_full_cover ? "full cover -- linear half OFF"
                                 : "linear branch on video rows"),
        t_vdn_read, t_sgate));
  }
  // The GPU has run the whole forward, write-backs included, so the
  // cache's bookkeeping can now say what its buffers hold.
  if (stream_commit) { skv->finish_commit(splan); }
  if (_lr_failed) {
    _lr_failed = false;
    return fail("HyperFlow H3 Flash: a low-rank projection ran with no "
                "scratch for its pair");
  }
  out.ok = true;
  return out;
}

}  // namespace genai
}  // namespace vpipe
