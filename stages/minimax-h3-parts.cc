#include "stages/minimax-h3-parts.h"

#include "generative-models/minimax-h3/metal-minimax-h3-audio-vae.h"
#include "generative-models/minimax-h3/metal-minimax-h3-transformer.h"
#include "generative-models/minimax-h3/metal-minimax-h3-video-vae.h"
#include "generative-models/minimax-h3/minimax-h3-image.h"
#include "generative-models/minimax-h3/minimax-h3-text-encoder.h"
#include "generative-models/magi2/magi2-layout.h"
#include "generative-models/minimax-h3/p-h3-image.h"
#include "stages/model-detect.h"
#include "stages/model-registry.h"

#include "common/flex-data.h"

#include <filesystem>
#include <fstream>
#include <system_error>
#include <vector>

namespace vpipe {
namespace minimax_h3_parts {

namespace fs = std::filesystem;

namespace {

// A path as one name: no trailing separator, so `filename()` and an
// equality with what a resolver returns read it as the same folder.
std::string
plain_(const std::string& path)
{
  fs::path p = fs::path(path).lexically_normal();
  if (p.has_parent_path() && p.filename().empty()) { p = p.parent_path(); }
  return p.string();
}

bool
is_image_root_(const std::string& root)
{
  return genai::h3i::is_root(root) || genai::ph3::is_root(root);
}

// Whether `root` says it is MiniMax-H3's: its DiT's config reads (a
// partition, a "-DiT" piece, a repack), or its model_index.json carries
// the release's `_minimax_h3` block.
bool
is_h3_root_(const std::string& root)
{
  genai::MetalMiniMaxH3Transformer::Config probe;
  if (genai::MetalMiniMaxH3Transformer::config_from_json(root, probe,
                                                         nullptr)) {
    return true;
  }
  std::ifstream in(fs::path(root) / "model_index.json");
  if (!in) { return false; }
  try {
    FlexData fd = FlexData::from_json(in);
    return fd.is_object() && fd.as_object().contains("_minimax_h3");
  } catch (...) {
    return false;
  }
}

// Whether `root` is MiniMax-H3's and names no VAE at all: what a DiT-only
// partition (the "-DiT" pieces) is. resolve_vae_dir hands the root back,
// and nothing at its top reads as a checkpoint config. The H3 marker
// first: many another family's root (RelayVSR, MAGI-2) has no config at
// its top either, and its VAE is not this key's to move.
bool
names_no_vae_(const std::string& root, const std::string& own)
{
  std::error_code ec;
  if (plain_(own) != plain_(root)) { return false; }
  if (!fs::is_directory(root, ec)) { return false; }
  if (fs::exists(fs::path(root) / "config.json", ec)) { return false; }
  return is_h3_root_(root);
}

std::string
resolved_(const SessionContextIntf* session, const std::string& ref)
{
  const std::string d = resolve_model_dir(session, ref);
  return d.empty() ? ref : d;
}

}  // namespace

std::string
text_encoder_at(const std::string& path)
{
  if (path.empty()) { return {}; }
  std::error_code ec;
  if (!fs::exists(path, ec)) { return {}; }
  const std::string r =
      genai::MiniMaxH3TextEncoder::resolve_encoder_dir(path);
  if (r.empty()) { return {}; }
  // A folder must carry its config (the Comfy-Org file carries it in its
  // metadata): the resolver hands an unknown folder back unchanged.
  if (fs::is_directory(r, ec) && !fs::exists(fs::path(r) / "config.json")) {
    return {};
  }
  genai::MiniMaxH3TextEncoder::Config c;
  if (!genai::MiniMaxH3TextEncoder::config_from_json(r, c, nullptr)) {
    return {};
  }
  return r;
}

std::string
video_vae_at(const std::string& path)
{
  if (path.empty()) { return {}; }
  std::error_code ec;
  if (!fs::exists(path, ec)) { return {}; }
  const std::string r =
      plain_(genai::MetalMiniMaxH3VideoVae::resolve_vae_dir(path));
  // The model's resolver answers with where the WEIGHTS are: a released
  // VAE's `source/`, whose own config is the legacy geometry with no
  // class. The VAE stages name the folder above it, whose config names
  // the class (resolve_vae_dir, vae_claim_dir) -- so that one first.
  std::vector<std::string> cands;
  if (fs::path(r).filename() == "source") {
    cands.push_back(fs::path(r).parent_path().string());
  }
  cands.push_back(r);
  for (const std::string& c : cands) {
    std::string unknown;
    if (builtin_vae_family(c, &unknown) != "minimax-h3") { continue; }
    genai::MetalMiniMaxH3VideoVae::Config vc;
    if (!genai::MetalMiniMaxH3VideoVae::config_from_json(c, vc, nullptr)) {
      continue;
    }
    return c;
  }
  return {};
}

std::string
audio_vae_at(const std::string& path)
{
  if (path.empty()) { return {}; }
  std::error_code ec;
  if (!fs::exists(path, ec)) { return {}; }
  const std::string r = genai::MetalMiniMaxH3AudioVae::resolve_vae_dir(path);
  if (r.empty()) { return {}; }
  genai::MetalMiniMaxH3AudioVae::Config ac;
  if (!genai::MetalMiniMaxH3AudioVae::config_from_json(r, ac, nullptr)) {
    return {};
  }
  return r;
}

bool
text_encoder_applies(const std::string& root)
{
  return !genai::ph3::is_root(root);
}

bool
video_vae_applies(const std::string& root)
{
  if (is_image_root_(root)) { return false; }
  // The root's OWN VAE decides: an H3 one (the keys move it), none (a
  // DiT-only partition: the keys supply it), anything else (another
  // family's model: the keys are not about it).
  const std::string own = resolve_vae_dir(root);
  std::string unknown;
  if (builtin_vae_family(own, &unknown) == "minimax-h3") { return true; }
  return unknown.empty() && names_no_vae_(root, own);
}

bool
audio_vae_applies(const std::string& root)
{
  return !is_image_root_(root);
}

bool
text_encoder_named(const Parts& parts, const std::string& root)
{
  return !parts.text_encoder.empty() && text_encoder_applies(root);
}

bool
video_vae_named(const Parts& parts, const std::string& root)
{
  return !parts.video_vae.empty() && video_vae_applies(root);
}

bool
audio_vae_named(const Parts& parts, const std::string& root)
{
  return !parts.audio_vae.empty() && audio_vae_applies(root);
}

std::string
text_encoder_root(const SessionContextIntf* session, const Parts& parts,
                  const std::string& root)
{
  return text_encoder_named(parts, root)
             ? resolved_(session, parts.text_encoder)
             : root;
}

std::string
video_vae_root(const SessionContextIntf* session, const Parts& parts,
               const std::string& root)
{
  return video_vae_named(parts, root) ? resolved_(session, parts.video_vae)
                                      : root;
}

std::string
audio_vae_root(const SessionContextIntf* session, const Parts& parts,
               const std::string& root)
{
  return audio_vae_named(parts, root) ? resolved_(session, parts.audio_vae)
                                      : root;
}

std::string
problem(const SessionContextIntf* session, const Parts& parts,
        const std::string& root, unsigned which)
{
  if ((which & kTextEncoder) != 0 && text_encoder_named(parts, root)) {
    const std::string p = resolved_(session, parts.text_encoder);
    if (text_encoder_at(p).empty()) {
      return std::string(kTextEncoderDir) + " '" + parts.text_encoder +
             "' (" + p + ") holds no MiniMax-H3 text encoder: name its "
             "folder (config.json and weights), a Comfy-Org text_encoders "
             "file, or a root holding text_encoder/";
    }
  }
  if ((which & kVideoVae) != 0 && video_vae_named(parts, root)) {
    const std::string p = resolved_(session, parts.video_vae);
    if (video_vae_at(p).empty()) {
      return std::string(kVideoVaeDir) + " '" + parts.video_vae + "' (" + p +
             ") holds no MiniMax-H3 video VAE: name video_vae/, a "
             "Comfy-Org vae file, or a root holding video_vae/";
    }
  }
  if ((which & kAudioVae) != 0 && audio_vae_named(parts, root)) {
    const std::string p = resolved_(session, parts.audio_vae);
    if (audio_vae_at(p).empty()) {
      return std::string(kAudioVaeDir) + " '" + parts.audio_vae + "' (" + p +
             ") holds no MiniMax-H3 audio VAE: name audio_vae/, a "
             "Comfy-Org vae file, or a root holding audio_vae/";
    }
  }
  return {};
}

FlexData
resolved_bag(const SessionContextIntf* session, const Parts& parts)
{
  FlexData out = FlexData::make_object();
  auto put = [&](std::string_view k, const std::string& v) {
    if (v.empty()) { return; }
    out.as_object().insert_or_assign(
        std::string(k), FlexData::make_string(resolved_(session, v)));
  };
  put(kTextEncoderDir, parts.text_encoder);
  put(kVideoVaeDir, parts.video_vae);
  put(kAudioVaeDir, parts.audio_vae);
  return out;
}

std::string
passed_over(const Parts& parts, const std::string& root)
{
  // MAGI-2's base model reads the keys as its own parts (magi2-parts/1).
  if (genai::magi2::is_base_root(root)) { return {}; }
  std::string keys;
  auto add = [&](std::string_view k) {
    if (!keys.empty()) { keys += ", "; }
    keys += k;
  };
  if (!parts.text_encoder.empty() && !text_encoder_applies(root)) {
    add(kTextEncoderDir);
  }
  if (!parts.video_vae.empty() && !video_vae_applies(root)) {
    add(kVideoVaeDir);
  }
  if (!parts.audio_vae.empty() && !audio_vae_applies(root)) {
    add(kAudioVaeDir);
  }
  if (keys.empty()) { return {}; }
  const char* why =
      genai::ph3::is_root(root)
          ? "a P-H3-Image root, whose encoder and VAE are its own"
      : genai::h3i::is_root(root)
          ? "a MiniMax-H3-Image root, whose image VAE is its own and "
            "which has no audio"
          : "a root whose VAE is not MiniMax-H3's";
  return keys + " passed over: '" + root + "' is " + why;
}

std::string
root_tokenizer(const Parts& parts, const std::string& root,
               const std::string& model_type)
{
  if (!text_encoder_named(parts, root)) { return {}; }
  std::error_code ec;
  auto in = [&](const fs::path& dir) -> std::string {
    for (const char* sub : {"tokenizer", "processor"}) {
      const fs::path t = dir / sub / "tokenizer.json";
      if (fs::exists(t, ec)) { return t.string(); }
    }
    return {};
  };
  const fs::path r(root);
  // A partition, a "-DiT" piece's folder, a diffusers root.
  if (std::string t = in(r); !t.empty()) { return t; }
  // A repack that keeps one tokenizer.json at its top (the 8-bit one).
  if (fs::exists(r / "tokenizer.json", ec)) {
    return (r / "tokenizer.json").string();
  }
  // MiniMaxAI's REPOSITORY root: a "-DiT" piece named by its models-DB
  // key resolves there, its tokenizer under the partition folder. The
  // record's partition first, then either -- their tokenizer and
  // processor files are byte for byte the same.
  const std::string p =
      genai::MetalMiniMaxH3Transformer::partition_of_model_type(model_type);
  std::vector<std::string> subs;
  if (p == "fl2va") { subs.push_back("FL2VA"); }
  if (p == "ref2va") { subs.push_back("Ref2VA"); }
  subs.push_back("FL2VA");
  subs.push_back("Ref2VA");
  for (const std::string& sub : subs) {
    if (std::string t = in(r / sub); !t.empty()) { return t; }
  }
  return {};
}

std::string
text_encoder_peer(const SessionContextIntf* session, const Parts& parts,
                  const std::string& root)
{
  if (text_encoder_named(parts, root)) {
    const std::string p = resolved_(session, parts.text_encoder);
    const std::string e = text_encoder_at(p);
    return e.empty() ? p : e;
  }
  return (fs::path(root) / "text_encoder").string();
}

}  // namespace minimax_h3_parts
}  // namespace vpipe
