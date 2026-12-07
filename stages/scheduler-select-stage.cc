#include "stages/scheduler-select-stage.h"
#include "generative-models/spec-keys.h"

#include "common/beat-payload-intf.h"
#include "common/flex-data.h"
#include "common/vpipe-format.h"
#include "generative-models/sigmas-as-run.h"
#include "interfaces/session-context-intf.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace vpipe {

namespace {

// Closed value sets for the editor's dropdowns (SpecExtra "choices").
// They must agree with the ctor's validation above, which stays the
// authority on what is accepted.
constexpr SpecExtra kTypeChoices[] = {
  {spec_key::kChoices, "simple,karras,exponential,boogu_v1,normal,"
                       "sgm_uniform,beta,linear_quadratic"},
};
constexpr SpecExtra kShiftTypeChoices[] = {
  {spec_key::kChoices, "exponential,linear"},
};
const ConfigKey kAttrs[] = {
  {.key = "type", .type = ConfigType::String, .required = false,
   .doc = "schedule: simple (default) | karras | exponential | boogu_v1 "
          "(Boogu-Image's logistic time shift; its sigmas ASCEND -- 0 is noise, "
          "1 is clean -- so it only fits a Boogu DiT) | normal | sgm_uniform "
          "| beta | linear_quadratic (ComfyUI's, computed as it does over the "
          "model's sigma table at `shift`: normal and sgm_uniform evenly "
          "spaced in its timestep, sgm_uniform one point short of the "
          "smallest; beta placed by a Beta(beta_alpha, beta_beta) quantile, "
          "more steps at both ends, a long one dropping repeats; "
          "linear_quadratic Mochi's, which the shift does not move). On "
          "minimax-h3 every type but simple is computed at the model "
          "config's schedule shift over generate-video's steps",
   .extra = kTypeChoices},
  {.key = "steps", .type = ConfigType::Int, .required = false,
   .doc = "override denoising steps (default 8)"},
  {.key = "shift", .type = ConfigType::Real, .required = false,
   .doc = "override mu / time-shift strength (default 1.15)"},
  {.key = "shift_type", .type = ConfigType::String, .required = false,
   .doc = "time-shift form: exponential (default) | linear",
   .extra = kShiftTypeChoices},
  {.key = "rho", .type = ConfigType::Real, .required = false,
   .doc = "karras curvature (default 7)"},
  {.key = "beta_alpha", .type = ConfigType::Real, .required = false,
   .doc = "beta only: the distribution's alpha (default 0.6; RES4LYF's "
          "beta57 is 0.5 with beta_beta 0.7)"},
  {.key = "beta_beta", .type = ConfigType::Real, .required = false,
   .doc = "beta only: the distribution's beta (default 0.6)"},
  {.key = "seq_len", .type = ConfigType::Int, .required = false,
   .doc = "boogu_v1 only: the STATIC token count its mu is read off, i.e. the "
          "checkpoint scheduler_config seq_len (default 4096 = 1K square)"},
  {.key = "base_shift", .type = ConfigType::Real, .required = false,
   .doc = "boogu_v1 only: mu at base_seq tokens (default 0.5)"},
  {.key = "max_shift", .type = ConfigType::Real, .required = false,
   .doc = "boogu_v1 only: mu at max_seq tokens (default 1.15)"},
  {.key = "sigmas", .type = ConfigType::String, .required = false,
   .doc = "the schedule AS RUN, comma-separated, strictly falling from at "
          "most 1 to exactly 0: \"1, 0.9, 0.75, 0.5, 0.2, 0\" (a ComfyUI "
          "SIGMAS list pastes as it is, brackets allowed; one that does "
          "not end at 0 -- a partial denoise -- is refused). Replaces "
          "the grid `type`, `steps` and `shift` make -- its count less "
          "one IS the step count. From noise it must start at 1. Not for "
          "boogu_v1 (refused). FLUX.3, MOSS-Image and Fibo 2.0 take only "
          "its count, said. Empty (default): the schedule the rest makes"},
};

const PortSpec kOports[] = {
  {.name = "scheduler",
   .doc = "scheduler spec {scheduler,type,steps,shift,shift_type,rho} "
          "(+ base_shift/max_shift/seq_len for boogu_v1)",
   .type = &typeid(FlexDataPayload), .clock_group = 0},
};
const StageSpec kSpec = {
  .type_name = "scheduler-select",
  .doc       = "Choose a diffusion sigma schedule (simple | karras | "
               "exponential | boogu_v1 | normal | sgm_uniform | beta | "
               "linear_quadratic) + steps/shift and emit its spec as a "
               "FlexData beat "
               "for a generate-image stage to latch. Model-agnostic (forwards the "
               "user's choice); config fields override the turbo defaults. Pairs "
               "with diffusion-sampler-select. 0 in / 1 out (emits once).",
  .display_name = "Scheduler Select",
  .category  = StageCategory::Generative,
  .iports    = {},
  .oports    = kOports,
  .attrs     = kAttrs,
};

}  // namespace

SchedulerSelectStage::SchedulerSelectStage(const SessionContextIntf* s,
                                           std::string               id,
                                           std::vector<InEdge>       iports,
                                           FlexData                  config)
  : TypedStage<SchedulerSelectStage>(s, std::move(id), std::move(iports),
                                     std::move(config))
{
  _type       = attr_str("type");
  _shift_type = attr_str("shift_type");
  _steps      = attr_int("steps");
  _shift      = attr_real("shift");
  _rho        = attr_real("rho");
  _beta_alpha = attr_real("beta_alpha");
  _beta_beta  = attr_real("beta_beta");
  _seq_len    = attr_int("seq_len");
  _base_shift = attr_real("base_shift");
  _max_shift  = attr_real("max_shift");
  if (const std::string t = attr_str("sigmas"); !t.empty()) {
    std::string why;
    if (!genai::parse_sigmas_as_run(t, &_sigmas, &why)) {
      fail_config(fmt("SchedulerSelectStage('{}'): sigmas: {} (got \"{}\")",
                      this->id(), why, t));
    }
  }
  namespace k = genai::scheduler_spec;
  if (!_type.empty() && _type != k::kSimple && _type != k::kKarras &&
      _type != k::kExponential && _type != k::kBooguV1 &&
      _type != k::kNormal && _type != k::kSgmUniform && _type != k::kBeta &&
      _type != k::kLinearQuadratic) {
    fail_config(fmt("SchedulerSelectStage('{}'): type must be simple | karras "
                    "| exponential | boogu_v1 | normal | sgm_uniform | beta | "
                    "linear_quadratic (got \"{}\")", this->id(), _type));
  }
  if (_type == k::kBooguV1 && !_sigmas.empty()) {
    fail_config(fmt("SchedulerSelectStage('{}'): sigmas are not for "
                    "boogu_v1, whose schedule ascends", this->id()));
  }
  const bool cfg = this->config().is_object();
  if (cfg && this->config().as_object().contains("beta_alpha") &&
      !(_beta_alpha > 0.0)) {
    fail_config(fmt("SchedulerSelectStage('{}'): beta_alpha must be > 0 "
                    "(got {})", this->id(), _beta_alpha));
  }
  if (cfg && this->config().as_object().contains("beta_beta") &&
      !(_beta_beta > 0.0)) {
    fail_config(fmt("SchedulerSelectStage('{}'): beta_beta must be > 0 "
                    "(got {})", this->id(), _beta_beta));
  }
  if (!_shift_type.empty() && _shift_type != "exponential" &&
      _shift_type != "linear") {
    fail_config(fmt("SchedulerSelectStage('{}'): shift_type must be exponential "
                    "| linear (got \"{}\")", this->id(), _shift_type));
  }
  allocate_oports(spec().oports.size());
}

SchedulerSelectStage::~SchedulerSelectStage() = default;

const StageSpec&
SchedulerSelectStage::spec() const noexcept
{
  return kSpec;
}

FlexData
SchedulerSelectStage::resolved_spec() const
{
  // Model-agnostic: this stage forwards the user's schedule choice and does NOT
  // read the model's scheduler config (the generate-image stage owns the model).
  // The built-in distilled-turbo defaults apply unless a config field overrides.
  std::string type = "simple", shift_type = "exponential";
  std::int64_t steps = 8;
  double shift = 1.15, rho = 7.0;

  // Explicit config fields override the built-in defaults.
  if (!_type.empty()) { type = _type; }
  if (_steps > 0) { steps = _steps; }
  if (_shift > 0.0) { shift = _shift; }
  if (!_shift_type.empty()) { shift_type = _shift_type; }
  if (_rho > 0.0) { rho = _rho; }
  // A schedule given as run is its own step count.
  if (!_sigmas.empty()) { steps = (std::int64_t)_sigmas.size() - 1; }

  namespace k = genai::scheduler_spec;
  FlexData fd = FlexData::make_object();
  auto o = fd.as_object();
  o.insert_or_assign(k::kScheduler, FlexData::make_string(k::kFlowMatch));
  o.insert_or_assign(k::kType, FlexData::make_string(type));
  o.insert_or_assign(k::kSteps, FlexData::make_int(steps));
  o.insert_or_assign(k::kShift, FlexData::make_real(shift));
  o.insert_or_assign(k::kShiftType, FlexData::make_string(shift_type));
  o.insert_or_assign(k::kRho, FlexData::make_real(rho));
  if (!_sigmas.empty()) {
    FlexData sg = FlexData::make_array();
    auto a = sg.as_array();
    for (double v : _sigmas) { a.push_back(FlexData::make_real(v)); }
    o.insert_or_assign(k::kSigmas, std::move(sg));
  }
  if (type == k::kBeta) {
    o.insert_or_assign(k::kBetaAlpha,
                       FlexData::make_real(_beta_alpha > 0.0 ? _beta_alpha
                                                             : 0.6));
    o.insert_or_assign(k::kBetaBeta,
                       FlexData::make_real(_beta_beta > 0.0 ? _beta_beta
                                                            : 0.6));
  }
  if (type == k::kBooguV1) {
    o.insert_or_assign(k::kSeqLen,
                       FlexData::make_int(_seq_len > 0 ? _seq_len : 4096));
    o.insert_or_assign(k::kBaseShift,
                       FlexData::make_real(_base_shift > 0.0 ? _base_shift
                                                             : 0.5));
    o.insert_or_assign(k::kMaxShift,
                       FlexData::make_real(_max_shift > 0.0 ? _max_shift
                                                            : 1.15));
    o.insert_or_assign(k::kBaseSeq, FlexData::make_int(256));
    o.insert_or_assign(k::kMaxSeq, FlexData::make_int(4096));
  }
  return fd;
}

void
SchedulerSelectStage::reset_run_state()
{
  // Per-launch reset. Stopping a pipeline destroys the RUNTIME, not the
  // stages: only unload / re-materialize destroys a Stage, so a plain
  // Stop-then-Start re-enters initialize() with this source already
  // exhausted from the previous run. Without this it would emit nothing
  // and signal done immediately, and every stage downstream of the
  // scheduler beat would sit idle while the pipeline "completed"
  // in milliseconds.
  _emitted = 0;
}

Job
SchedulerSelectStage::process(RuntimeContext& ctx)
{
  if (_emitted > 0) { ctx.signal_done(); co_return; }
  FlexData fd = resolved_spec();
  {
    auto o = fd.as_object();
    session()->info(fmt(
        "SchedulerSelectStage('{}'): scheduler = {} ({} steps, shift {} {}, "
        "rho {})", this->id(), std::string(o.at("type").as_string("")),
        o.at("steps").as_int(0), o.at("shift").as_real(0.0),
        std::string(o.at("shift_type").as_string("")),
        o.at("rho").as_real(0.0)));
  }
  co_await ctx.write(0, make_payload<FlexDataPayload>(std::move(fd)));
  ++_emitted;
  ctx.signal_done();   // one-shot source: emit then close.
}

VPIPE_REGISTER_STAGE(SchedulerSelectStage)
VPIPE_REGISTER_SPEC(SchedulerSelectStage, kSpec)

}
