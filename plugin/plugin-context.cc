#include "plugin/plugin-context.h"
#include "plugin/plugin-abi.h"
#include "pipeline/stage-consumer-types.h"

#include "common/vpipe-format.h"
#include "interfaces/session-context-intf.h"
#include "interfaces/session-services-intf.h"

#include "vpipe-version.h"

#ifdef VPIPE_BUILD_APPLE_SILICON
#include "apple-silicon/metal-compute/metal-compute.h"
// The whole generative-models subsystem -- the video family registry with
// it -- builds under VPIPE_BUILD_APPLE_SILICON, so this include and the
// registry call below carry the same gate metal libraries do.
#include "generative-models/quantize-family-registry.h"
#include "generative-models/vae-model-registry.h"
#include "generative-models/conditioner-profile.h"
#include "generative-models/detect-profile.h"
#include "generative-models/family-profile.h"
#include "generative-models/image-model-registry.h"
#include "generative-models/video-model-registry.h"
#endif

namespace vpipe {

namespace {

// libvpipe version string, e.g. "0.1 (a1b2c3d4*0)". Built once from the
// generated vpipe-version.h macros (available on the build include path
// because this TU compiles into libvpipe).
const std::string&
host_version_string_()
{
  static const std::string v =
      std::string(VPIPE_VERSION_MAJOR) + "." + VPIPE_VERSION_MINOR
      + " (" + GIT_HASH + ")";
  return v;
}

}  // namespace

VpipePluginContext::VpipePluginContext(const SessionContextIntf* session,
                                       std::string_view          plugin_name,
                                       std::uint32_t             plugin_abi)
  : _session(session), _plugin(plugin_name), _plugin_abi(plugin_abi)
{
}

bool
VpipePluginContext::has_feature(std::string_view feature) const noexcept
{
  return host_has_feature(feature);
}

std::span<const std::string_view>
host_features() noexcept
{
  // The features ABI 8 shipped with. Append; never remove one while the
  // ABI that introduced it is inside the support window.
  static constexpr std::string_view kFeatures[] = {
    VPIPE_FEATURE_STAGE_COMMANDS,
    VPIPE_FEATURE_KERNEL_CONTRACT,
    VPIPE_FEATURE_NAMED_OUTPUTS,
    VPIPE_FEATURE_FAMILY_PROFILES,
    VPIPE_FEATURE_ACCEL_BAG,
    // Added after ABI 8 first shipped.
    VPIPE_FEATURE_KERNEL_CONTRACT_2,
    VPIPE_FEATURE_CONTENT_SCREEN,
    VPIPE_FEATURE_VIDEO_TURN,
    VPIPE_FEATURE_PERF_FLOPS,
    VPIPE_FEATURE_COMMAND_STREAM_BUFFERS,
    VPIPE_FEATURE_ANE_ADAPTERS,
    VPIPE_FEATURE_KERNEL_TUNING,
    VPIPE_FEATURE_MODEL_SOURCES,
    VPIPE_FEATURE_TENSOR_PARALLEL,
    VPIPE_FEATURE_TENSOR_PARALLEL_DECODE,
    VPIPE_FEATURE_TENSOR_PARALLEL_FLUX3,
    VPIPE_FEATURE_TENSOR_PARALLEL_QI21,
    VPIPE_FEATURE_TENSOR_PARALLEL_FLUX3_2,
    VPIPE_FEATURE_TENSOR_PARALLEL_QI21_2,
    VPIPE_FEATURE_TENSOR_PARALLEL_KREA2,
    VPIPE_FEATURE_TENSOR_PARALLEL_MOSS_IMAGE,
    VPIPE_FEATURE_TENSOR_PARALLEL_ANE,
    VPIPE_FEATURE_TENSOR_PARALLEL_Z_IMAGE,
    VPIPE_FEATURE_TENSOR_PARALLEL_FIBO2,
    VPIPE_FEATURE_TENSOR_PARALLEL_PROMPT_BANDS,
    VPIPE_FEATURE_TENSOR_PARALLEL_TAOMATE_LORA,
    VPIPE_FEATURE_TENSOR_PARALLEL_PI_H3,
    VPIPE_FEATURE_TENSOR_PARALLEL_TRAIN,
    VPIPE_FEATURE_DATA_PARALLEL_TRAIN,
    VPIPE_FEATURE_TENSOR_PARALLEL_TRAIN_IMAGES,
    VPIPE_FEATURE_FAR_MEMORY,
    VPIPE_FEATURE_TENSOR_PARALLEL_MAGI2_MOE_HEADS,
    VPIPE_FEATURE_TENSOR_PARALLEL_MAGI2_PACKS,
    VPIPE_FEATURE_TENSOR_PARALLEL_CHECKPOINT_ID,
    VPIPE_FEATURE_TENSOR_PARALLEL_FLASH,
    VPIPE_FEATURE_TENSOR_PARALLEL_VIDU_S3,
    VPIPE_FEATURE_TENSOR_PARALLEL_IDEOGRAM46,
    VPIPE_FEATURE_SIGMAS_AS_RUN,
    VPIPE_FEATURE_MINIMAX_H3_PARTS,
    VPIPE_FEATURE_MINIMAX_H3_KEYFRAMES_WITH_REFERENCES,
    VPIPE_FEATURE_TENSOR_PARALLEL_DWD_ULTRAFRAME,
    VPIPE_FEATURE_MINIMAX_H3_CONTROL_BESIDE_CONDITIONS,
    VPIPE_FEATURE_MINIMAX_H3_SEVERAL_CONTROLS,
    VPIPE_FEATURE_MINIMAX_H3_PIXEL_UPSCALE,
    VPIPE_FEATURE_MINIMAX_H3_PINS,
    VPIPE_FEATURE_MINIMAX_H3_SECOND_PASS,
    VPIPE_FEATURE_MINIMAX_H3_SECOND_PASS_GRID,
    VPIPE_FEATURE_MINIMAX_H3_VIDEO_ATTENTION,
    VPIPE_FEATURE_MINIMAX_H3_SPARK_ATTN,
    VPIPE_FEATURE_TENSOR_PARALLEL_SPARK_ATTN,
    VPIPE_FEATURE_TENSOR_PARALLEL_VIDEO_ATTENTION,
    VPIPE_FEATURE_MESH,
    VPIPE_FEATURE_DEPTH_ANYTHING3_PICTURE,
    VPIPE_FEATURE_MAGI2_DIT_DIR,
    VPIPE_FEATURE_MAGI2_COMFY_FORMS,
    VPIPE_FEATURE_MAGI2_FRAME,
    VPIPE_FEATURE_MAGI2_PARTS,
    VPIPE_FEATURE_MINIMAX_H3_EVERWORLD_OMNI,
    VPIPE_FEATURE_MINIMAX_H3_INT8_VIDEO_VAE,
    VPIPE_FEATURE_MINIMAX_H3_CODEC_PRUNING,
    VPIPE_FEATURE_TENSOR_PARALLEL_CODEC_PRUNING,
    VPIPE_FEATURE_SHOT_DETECT,
    VPIPE_FEATURE_FACE_REFINE,
    VPIPE_FEATURE_MULTI_CHAT_HOST,
  };
  return kFeatures;
}

bool
host_has_feature(std::string_view feature) noexcept
{
  for (std::string_view f : host_features()) {
    if (f == feature) { return true; }
  }
  return false;
}

std::uint32_t
VpipePluginContext::abi_version() const noexcept
{
  return VPIPE_PLUGIN_ABI_VERSION;
}

std::string_view
VpipePluginContext::host_version() const noexcept
{
  return host_version_string_();
}

void
VpipePluginContext::register_stage(std::string_view       type_name,
                                   StageRegistry::Factory factory,
                                   const StageSpec*       spec)
{
  // register_type is first-wins and idempotent (a TypedStage also self-
  // registers at load). set_spec attaches the formal description.
  StageRegistry::get().register_type(type_name, factory);
  if (spec != nullptr) {
    StageRegistry::get().set_spec(type_name, spec);
  }
  if (_session != nullptr) {
    _session->log_normal(fmt(
        "plugin '{}': registered stage type '{}'", _plugin, type_name));
  }
}

bool
VpipePluginContext::register_video_family(
    std::unique_ptr<genai::VideoModelFamily> family)
{
  if (!family) { return false; }
#ifdef VPIPE_BUILD_APPLE_SILICON
  // Read the tag BEFORE the move: after it, `family` is null.
  const std::string tag(family->tag());
  const bool ok =
      genai::VideoModelRegistry::get().add(std::move(family));
  if (_session != nullptr) {
    if (ok) {
      _session->log_normal(fmt(
          "plugin '{}': registered video model family '{}'", _plugin, tag));
    } else {
      _session->warn(fmt(
          "plugin '{}': video model family '{}' was NOT registered -- that "
          "tag is already taken (or the family could not name itself). The "
          "family already present keeps the tag", _plugin, tag));
    }
  }
  return ok;
#else
  // `family` is destroyed here, which needs the type complete -- and on
  // a non-apple build it is not. Leak the pointer rather than pretend:
  // this branch cannot be reached by a working plugin (there is no
  // generate-video to register with), and a plugin that gets here is
  // already misbuilt.
  (void)family.release();
  if (_session != nullptr) {
    _session->warn(fmt(
        "plugin '{}': video model families are unsupported in this build",
        _plugin));
  }
  return false;
#endif
}

bool
VpipePluginContext::register_image_family(
    std::unique_ptr<genai::ImageModelFamily> family)
{
  if (!family) { return false; }
#ifdef VPIPE_BUILD_APPLE_SILICON
  // Read the tag BEFORE the move: after it, `family` is null.
  const std::string tag(family->tag());
  const bool ok =
      genai::ImageModelRegistry::get().add(std::move(family));
  if (_session != nullptr) {
    if (ok) {
      _session->log_normal(fmt(
          "plugin '{}': registered image model family '{}'", _plugin, tag));
    } else {
      _session->warn(fmt(
          "plugin '{}': image model family '{}' was NOT registered -- that "
          "tag is already taken (or the family could not name itself). The "
          "family already present keeps the tag", _plugin, tag));
    }
  }
  return ok;
#else
  // `family` is destroyed here, which needs the type complete -- and on
  // a non-apple build it is not. Leak the pointer rather than pretend:
  // this branch cannot be reached by a working plugin (there is no
  // generate-image to register with), and a plugin that gets here is
  // already misbuilt.
  (void)family.release();
  if (_session != nullptr) {
    _session->warn(fmt(
        "plugin '{}': image model families are unsupported in this build",
        _plugin));
  }
  return false;
#endif
}

bool
VpipePluginContext::register_family_profile(std::string domain,
                                            std::string family,
                                            FlexData profile)
{
  if (domain.empty() || family.empty()) { return false; }
  // NOT gated on VPIPE_BUILD_APPLE_SILICON, unlike the family
  // registrations beside it: a profile is a FlexData in a map, with no
  // Metal type in it anywhere. A plugin that registers one on a build
  // with no diffusion stages simply has nothing read it, which is the
  // same as a graph that never wired a conditioner.
  const std::string tag = family;
  const std::string dom = domain;
  // Read before the move. A detect profile names the catalogue types
  // the family's checkpoints are filed under, which the pickers filter
  // on; a conditioning profile says `diffusion-conditioner` runs it.
  std::string types;
  if (dom == genai::detect::kDomain) {
    for (std::string_view k :
         {genai::detect::kModelType, genai::detect::kModelTypeEdit}) {
      const std::string t = genai::profile::text(&profile, k, "");
      if (!t.empty()) { types += (types.empty() ? "" : ",") + t; }
    }
  }
  const bool ok = genai::profile::Registry::get().add(
      std::move(domain), std::move(family), std::move(profile));
  if (ok && !types.empty()) { register_type_aliases(tag, types); }
  if (ok && dom == genai::cond::kDomain) {
    register_consumer_types("diffusion-conditioner", tag);
  }
  if (_session != nullptr) {
    if (ok) {
      _session->log_normal(fmt(
          "plugin '{}': registered '{}' profile for '{}'", _plugin, dom,
          tag));
    } else {
      _session->warn(fmt(
          "plugin '{}': '{}' profile for '{}' was NOT registered -- that "
          "family already has one. The profile already present keeps the "
          "family", _plugin, dom, tag));
    }
  }
  return ok;
}

bool
VpipePluginContext::register_vae_family(
    std::unique_ptr<genai::VaeModelFamily> family)
{
  if (!family) { return false; }
#ifdef VPIPE_BUILD_APPLE_SILICON
  // Read the tag BEFORE the move: after it, `family` is null.
  const std::string tag(family->tag());
  const bool ok =
      genai::VaeModelRegistry::get().add(std::move(family));
  if (_session != nullptr) {
    if (ok) {
      _session->log_normal(fmt(
          "plugin '{}': registered VAE family '{}'", _plugin, tag));
    } else {
      _session->warn(fmt(
          "plugin '{}': VAE family '{}' was NOT registered -- that "
          "tag is already taken, collides with a built-in family name, (or the family could not name itself). The "
          "family already present keeps the tag", _plugin, tag));
    }
  }
  return ok;
#else
  // `family` is destroyed here, which needs the type complete -- and on
  // a non-apple build it is not. Leak the pointer rather than pretend:
  // this branch cannot be reached by a working plugin (there is no
  // vae-decode to register with), and a plugin that gets here is
  // already misbuilt.
  (void)family.release();
  if (_session != nullptr) {
    _session->warn(fmt(
        "plugin '{}': VAE families are unsupported in this build",
        _plugin));
  }
  return false;
#endif
}

bool
VpipePluginContext::register_quantize_family(
    std::unique_ptr<genai::QuantizableFamily> family)
{
  if (!family) { return false; }
#ifdef VPIPE_BUILD_APPLE_SILICON
  // Read the tag BEFORE the move: after it, `family` is null.
  const std::string tag(family->tag());
  const bool ok =
      genai::QuantizeFamilyRegistry::get().add(std::move(family));
  if (_session != nullptr) {
    if (ok) {
      _session->log_normal(fmt(
          "plugin '{}': registered quantizable family '{}'", _plugin, tag));
    } else {
      _session->warn(fmt(
          "plugin '{}': quantizable family '{}' was NOT registered -- that "
          "tag is already taken, collides with a built-in family name, (or "
          "the family could not name itself). The family already present "
          "keeps the tag", _plugin, tag));
    }
  }
  return ok;
#else
  // Destroying `family` needs the type complete, which it is not on a
  // non-apple build. Leak rather than pretend: there is no
  // model-quantize to register with here, so a plugin reaching this is
  // already misbuilt.
  (void)family.release();
  if (_session != nullptr) {
    _session->warn(fmt(
        "plugin '{}': quantizable families are unsupported in this build",
        _plugin));
  }
  return false;
#endif
}

std::size_t
VpipePluginContext::register_catalog_entries(
    std::vector<ModelCatalogEntry> entries)
{
  const std::size_t asked = entries.size();
  const std::size_t taken = ::vpipe::register_catalog_entries(std::move(entries));
  if (_session != nullptr) {
    if (taken == asked) {
      _session->log_normal(fmt(
          "plugin '{}': added {} model catalogue entries", _plugin, taken));
    } else {
      // Not an error -- two plugins can legitimately ship the same repo --
      // but a silent drop would leave a menu row missing with no reason.
      _session->log_normal(fmt(
          "plugin '{}': added {} of {} model catalogue entries ({} already "
          "catalogued)", _plugin, taken, asked, asked - taken));
    }
  }
  return taken;
}

bool
VpipePluginContext::register_metal_library(std::string_view name,
                                           const void*      bytes,
                                           std::size_t      n)
{
#ifdef VPIPE_BUILD_APPLE_SILICON
  metal_compute::MetalCompute* mc =
      _session ? _session->services()->metal_compute() : nullptr;
  if (mc == nullptr || !mc->valid()) {
    if (_session != nullptr) {
      _session->warn(fmt(
          "plugin '{}': metal-compute unavailable; cannot register metal "
          "library '{}'", _plugin, name));
    }
    return false;
  }
  return mc->register_metal_library(
      name, static_cast<const unsigned char*>(bytes), n);
#else
  (void)bytes;
  (void)n;
  if (_session != nullptr) {
    _session->warn(fmt(
        "plugin '{}': metal libraries are unsupported in this build "
        "(cannot register '{}')", _plugin, name));
  }
  return false;
#endif
}

bool
VpipePluginContext::register_metal_library_file(std::string_view name,
                                                std::string_view path)
{
#ifdef VPIPE_BUILD_APPLE_SILICON
  metal_compute::MetalCompute* mc =
      _session ? _session->services()->metal_compute() : nullptr;
  if (mc == nullptr || !mc->valid()) {
    if (_session != nullptr) {
      _session->warn(fmt(
          "plugin '{}': metal-compute unavailable; cannot register metal "
          "library '{}'", _plugin, name));
    }
    return false;
  }
  return mc->register_metal_library_file(name, path);
#else
  (void)path;
  if (_session != nullptr) {
    _session->warn(fmt(
        "plugin '{}': metal libraries are unsupported in this build "
        "(cannot register '{}')", _plugin, name));
  }
  return false;
#endif
}

}
