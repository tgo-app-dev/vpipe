#include "generative-models/moss-sfx/moss-sfx-protocol.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace vpipe::genai::moss_sfx {

namespace {

bool
is_space_(unsigned char c)
{
  return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' ||
         c == '\v';
}

}  // namespace

double
round_tenth(double seconds)
{
  // nearbyint is half-to-even under the default rounding mode, which is
  // what Python 3's round() does.
  return std::nearbyint(seconds * 10.0) / 10.0;
}

std::string
format_prompt(std::string_view caption, double seconds, bool append_duration)
{
  std::string out;
  out.reserve(caption.size() + 24);
  bool gap = false;
  for (unsigned char c : caption) {
    if (is_space_(c)) {
      gap = !out.empty();
      continue;
    }
    if (gap) {
      out.push_back(' ');
      gap = false;
    }
    out.push_back(static_cast<char>(c));
  }
  if (append_duration) {
    char buf[32];
    const double shown = round_tenth(seconds);
    std::snprintf(buf, sizeof(buf), " duration: %.1fs", shown);
    out += buf;
  }
  return out;
}

int
pcm_samples(double seconds, int sample_rate)
{
  if (sample_rate <= 0) { return 0; }
  const double s = std::clamp(round_tenth(seconds), 0.0, (double)kMaxSeconds);
  const auto n = (long long)std::llround(s * (double)sample_rate);
  const long long cap = (long long)sample_rate * kMaxSeconds;
  return (int)std::clamp(n, 0LL, cap);
}

int
latent_frames(int hop, int sample_rate, int max_seconds)
{
  if (hop <= 0 || sample_rate <= 0 || max_seconds <= 0) { return 0; }
  const long long n = (long long)sample_rate * max_seconds;
  return (int)(n / hop);
}

double
clamp_seconds(double requested)
{
  if (!(requested > 0.0)) { return kDefaultSeconds; }
  return std::min(requested, (double)kMaxSeconds);
}

Schedule
make_schedule(int steps, float shift, float sigma_min, float sigma_max)
{
  Schedule s;
  if (steps < 1) { return s; }
  // extra_one_step: linspace(sigma_max, sigma_min, steps + 1)[:-1].
  // torch.linspace of a float32 tensor steps in float32:
  //   v[i] = start + (end - start) * i / (n - 1)
  const int n = steps + 1;
  s.sigmas.resize((std::size_t)steps);
  s.timesteps.resize((std::size_t)steps);
  const float start = sigma_max;
  const float end = sigma_min;
  for (int i = 0; i < steps; ++i) {
    const float u = start + (end - start) * (float)i / (float)(n - 1);
    const float sig = shift * u / (1.0f + (shift - 1.0f) * u);
    s.sigmas[(std::size_t)i] = sig;
    s.timesteps[(std::size_t)i] = sig * (float)kTrainTimesteps;
  }
  return s;
}

void
euler_step(std::vector<float>* x, const std::vector<float>& pred,
           float sigma, float sigma_next)
{
  if (x == nullptr || x->size() != pred.size()) { return; }
  const float dt = sigma_next - sigma;
  for (std::size_t i = 0; i < x->size(); ++i) {
    (*x)[i] += pred[i] * dt;
  }
}

void
apply_cfg(const std::vector<float>& pos, const std::vector<float>& neg,
          float cfg, std::vector<float>* out)
{
  if (out == nullptr || pos.size() != neg.size()) { return; }
  out->resize(pos.size());
  for (std::size_t i = 0; i < pos.size(); ++i) {
    (*out)[i] = neg[i] + cfg * (pos[i] - neg[i]);
  }
}

}  // namespace vpipe::genai::moss_sfx
