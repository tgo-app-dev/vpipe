#include "generative-models/magi2/magi2-base.h"

#include "generative-models/magi2/metal-magi2-dit.h"
#include "generative-models/shared/torch-randn.h"

#include <CommonCrypto/CommonDigest.h>

#include <cmath>
#include <cstring>

namespace vpipe {
namespace genai {
namespace magi2 {
namespace base {

namespace {

struct Size {
  const char* res;
  const char* aspect;
  int w, h;
};

constexpr Size kSizes[] = {
    {"540p", "16:9", 896, 512},   {"540p", "9:16", 512, 896},
    {"540p", "4:3", 832, 624},    {"540p", "3:4", 624, 832},
    {"540p", "1:1", 720, 720},    {"540p", "21:9", 1120, 480},
    {"720p", "16:9", 1280, 720},  {"720p", "9:16", 720, 1280},
    {"720p", "4:3", 1120, 832},   {"720p", "3:4", 832, 1120},
    {"720p", "1:1", 960, 960},    {"720p", "21:9", 1472, 640},
};

// _snap: a frame count within 1e-6 of an integer counts as it.
double
snap(double f)
{
  const double r = std::nearbyint(f);
  return std::fabs(f - r) <= 1e-6 ? r : f;
}

// torch.linspace in float32 (ATen's two-sided form, one fma a node: see
// MOSS-Image's linspace_f32_).
std::vector<float>
linspace_f32(float start, float end, int n)
{
  std::vector<float> out((std::size_t)(n > 0 ? n : 0));
  if (n <= 0) { return out; }
  if (n == 1) {
    out[0] = start;
    return out;
  }
  const float step = (end - start) / (float)(n - 1);
  const int halfway = n / 2;
  for (int i = 0; i < n; ++i) {
    out[(std::size_t)i] = i < halfway
                              ? std::fma(step, (float)i, start)
                              : std::fma(-step, (float)(n - i - 1), end);
  }
  return out;
}

}  // namespace

bool
size_of(const std::string& resolution, const std::string& aspect,
        int* width, int* height)
{
  for (const Size& s : kSizes) {
    if (resolution == s.res && aspect == s.aspect) {
      *width = s.w;
      *height = s.h;
      return true;
    }
  }
  return false;
}

int
tail_frames(double fps)
{
  return fps == 25.0 ? 1 : 0;
}

bool
latent_lengths(double seconds, double fps, int* video, int* audio)
{
  if (!std::isfinite(seconds) || seconds <= 0.0 || !(fps > 0.0)) {
    return false;
  }
  const int tail = tail_frames(fps);
  const double v =
      std::ceil((snap(seconds * fps) - 1.0 - tail) / kStride) + 1.0;
  const int T = v < 1.0 ? 1 : (int)v;
  const double clip = (1.0 + kStride * (T - 1) + tail) / fps;
  const double a = std::ceil(clip * 44100.0 / 1024.0);
  *video = T;
  *audio = a < 1.0 ? 1 : (int)a;
  return true;
}

std::vector<float>
grid(int steps, double shift)
{
#pragma clang fp contract(off)
  std::vector<float> t = linspace_f32(1.0f, 0.0f, steps + 1);
  // torch: a python float times a float32 tensor is float32 arithmetic.
  const float s = (float)shift;
  const float sm1 = (float)(shift - 1.0);
  for (float& x : t) { x = (s * x) / (1.0f + sm1 * x); }
  return t;
}

std::uint64_t
stream_seed(std::uint64_t seed, const std::string& stream)
{
  const std::string key = std::to_string(seed) + ":" + stream;
  unsigned char d[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256(key.data(), (CC_LONG)key.size(), d);
  std::uint64_t v = 0;
  for (int i = 7; i >= 0; --i) { v = (v << 8) | d[i]; }
  return v & ((std::uint64_t(1) << 63) - 1);
}

std::vector<float>
noise(std::uint64_t seed, const std::string& stream, std::size_t n)
{
  TorchCpuRandn g(stream_seed(seed, stream));
  return g.randn(n);
}

bool
run(MetalMagi2Dit& dit, const Run& r, std::vector<float>* video,
    std::vector<float>* audio, std::string* err)
{
#pragma clang fp contract(off)
  const MetalMagi2Dit::Config& c = dit.config();
  if (r.T <= 0 || r.h <= 0 || r.w <= 0 || r.audio_len <= 0 ||
      r.steps <= 0 || r.text == nullptr || r.text_len <= 0) {
    if (err != nullptr) { *err = "MAGI-2: an empty request"; }
    return false;
  }
  const std::size_t HW = (std::size_t)r.h * r.w;
  const std::size_t V = (std::size_t)c.video_c * r.T * HW;
  const std::size_t A = (std::size_t)r.audio_len * c.audio_c;
  std::vector<float> x = noise(r.seed, "base_video", V);
  std::vector<float> a = noise(r.seed, "base_audio", A);
  const std::vector<float> vts = grid(r.steps, r.video_shift);
  const std::vector<float> ats = grid(r.steps, r.audio_shift);
  // hold(): frame 0 of every channel the clean picture.
  auto hold = [&](std::vector<float>& v) {
    if (r.first_frame == nullptr) { return; }
    for (int ch = 0; ch < c.video_c; ++ch) {
      std::copy(r.first_frame + (std::size_t)ch * HW,
                r.first_frame + (std::size_t)(ch + 1) * HW,
                v.begin() + (long)((std::size_t)ch * r.T * HW));
    }
  };
  std::vector<float> vv, va, x0;
  for (int i = 0; i < r.steps; ++i) {
    if (r.progress && !r.progress(i, r.steps)) {
      if (err != nullptr) { err->clear(); }
      return false;
    }
    hold(x);
    MetalMagi2Dit::Sample s;
    s.T = r.T;
    s.H = r.h;
    s.W = r.w;
    s.video = x.data();
    s.audio_len = r.audio_len;
    s.audio = a.data();
    s.text_len = r.text_len;
    s.text = r.text;
    s.t = vts[(std::size_t)i];
    s.step = i;
    s.frame_t.assign((std::size_t)r.T, vts[(std::size_t)i]);
    if (r.first_frame != nullptr) { s.frame_t[0] = 0.0f; }
    s.t_audio = ats[(std::size_t)i];
    s.fps = (float)r.fps;
    s.stride = kStride;
    s.ref_images = r.ref_images;
    s.ref_videos = r.ref_videos;
    s.ref_audios = r.ref_audios;
    if (r.before_step) { r.before_step(i); }
    if (!dit.forward(s, &vv, &va, err)) { return false; }
    if (r.preview && r.preview_wanted && r.preview_wanted(i + 1, r.steps)) {
      const float t = vts[(std::size_t)i];
      x0.resize(V);
      for (std::size_t k = 0; k < V; ++k) { x0[k] = x[k] - t * vv[k]; }
      hold(x0);
      r.preview(i + 1, r.steps, x0);
    }
    // x - v (t_i - t_i+1), the difference a float32 scalar as torch's.
    const float dv = vts[(std::size_t)i] - vts[(std::size_t)i + 1];
    const float da = ats[(std::size_t)i] - ats[(std::size_t)i + 1];
    for (std::size_t k = 0; k < V; ++k) { x[k] = x[k] - vv[k] * dv; }
    for (std::size_t k = 0; k < A; ++k) { a[k] = a[k] - va[k] * da; }
    hold(x);
  }
  if (r.progress) { r.progress(r.steps, r.steps); }
  *video = std::move(x);
  *audio = std::move(a);
  return true;
}

}  // namespace base
}  // namespace magi2
}  // namespace genai
}  // namespace vpipe
