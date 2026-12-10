#include "ideogram46-layout.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

// The schedule and the rotary angles restate float32 arithmetic node by
// node; a contracted multiply-add would round once where torch rounds
// twice.
#pragma clang fp contract(off)

namespace vpipe {
namespace genai {
namespace ideogram46 {

std::string
prompt_template(const std::string& prompt, bool with_references)
{
  std::string s = "<|im_start|>user\n" + prompt + "<|im_end|>\n";
  if (!with_references) { s += "<|im_start|>assistant\n"; }
  return s;
}

bool
build_layout(int text, const std::vector<RefGrid>& refs, int gh, int gw,
             Layout* out, std::string* err)
{
  auto fail = [&](const char* m) {
    if (err) { *err = m; }
    return false;
  };
  if (text < 0) { return fail("negative text length"); }
  if (gh <= 0 || gw <= 0) { return fail("empty image grid"); }
  Layout L;
  L.text = text;
  L.refs = refs;
  L.gh = gh;
  L.gw = gw;
  for (const RefGrid& r : refs) {
    if (r.gh <= 0 || r.gw <= 0) { return fail("empty reference grid"); }
    L.ref_rows += r.gh * r.gw;
  }
  const int n = L.rows();
  L.pos.assign((std::size_t)n * 3, 0);
  L.ind.assign((std::size_t)n, 0);
  auto set = [&](int row, int t, int h, int w) {
    std::int32_t* p = &L.pos[(std::size_t)row * 3];
    p[0] = t;
    p[1] = h;
    p[2] = w;
  };
  for (int p = 0; p < text; ++p) {
    set(p, p, p, p);
    L.ind[(std::size_t)p] = kTextIndicator;
  }
  // _reference_position_ids: each grid at its offset past the previous
  // one's extent, then the whole run moved to start at the text's length
  // (the minimum over the run is the first block's offset, 1).
  if (!refs.empty()) {
    std::vector<std::int32_t> rp;
    rp.reserve((std::size_t)L.ref_rows * 3);
    int next_start = 0;
    std::int32_t lo = std::numeric_limits<std::int32_t>::max();
    for (const RefGrid& r : refs) {
      const int offset = next_start + 1;
      for (int i = 0; i < r.gh; ++i) {
        for (int j = 0; j < r.gw; ++j) {
          rp.push_back(offset);
          rp.push_back(i + offset);
          rp.push_back(j + offset);
          lo = std::min<std::int32_t>(lo, offset);
        }
      }
      next_start = offset + std::max(r.gh, r.gw);
    }
    for (int k = 0; k < L.ref_rows; ++k) {
      const int row = L.ref0() + k;
      set(row, rp[(std::size_t)k * 3] - lo + text,
          rp[(std::size_t)k * 3 + 1] - lo + text,
          rp[(std::size_t)k * 3 + 2] - lo + text);
      L.ind[(std::size_t)row] = kReferenceIndicator;
    }
  }
  for (int i = 0; i < gh; ++i) {
    for (int j = 0; j < gw; ++j) {
      const int row = L.img0() + i * gw + j;
      set(row, kImagePositionOffset, i + kImagePositionOffset,
          j + kImagePositionOffset);
      L.ind[(std::size_t)row] = kImageIndicator;
    }
  }
  *out = std::move(L);
  return true;
}

namespace {

float
round_bf16_(float x)
{
  std::uint32_t u;
  std::memcpy(&u, &x, 4);
  if ((u & 0x7f800000u) == 0x7f800000u) { return x; }
  u += 0x7fffu + ((u >> 16) & 1u);
  u &= 0xffff0000u;
  float r;
  std::memcpy(&r, &u, 4);
  return r;
}

}  // namespace

void
mrope_tables(const Layout& lay, int head_dim, double theta,
             const int section[3], bool round_bf16,
             std::vector<float>* cos_out, std::vector<float>* sin_out)
{
  const int half = head_dim / 2;
  // inv_freq = 1 / base ** (arange(0, D, 2, f32) / D), all in float32.
  std::vector<float> inv((std::size_t)half);
  for (int i = 0; i < half; ++i) {
    const float e = (float)(2 * i) / (float)head_dim;
    const float p = std::pow((float)theta, e);
    inv[(std::size_t)i] = 1.0f / p;
  }
  // Which axis each frequency reads.
  std::vector<int> axis((std::size_t)half, 0);
  for (int a = 1; a <= 2; ++a) {
    for (int i = a; i < section[a] * 3 && i < half; i += 3) {
      axis[(std::size_t)i] = a;
    }
  }
  const int n = lay.rows();
  cos_out->assign((std::size_t)n * half, 0.0f);
  sin_out->assign((std::size_t)n * half, 0.0f);
  for (int r = 0; r < n; ++r) {
    const std::int32_t* p = &lay.pos[(std::size_t)r * 3];
    for (int i = 0; i < half; ++i) {
      const float f = (float)p[axis[(std::size_t)i]] * inv[(std::size_t)i];
      float c = (float)std::cos((double)f);
      float s = (float)std::sin((double)f);
      if (round_bf16) {
        c = round_bf16_(c);
        s = round_bf16_(s);
      }
      (*cos_out)[(std::size_t)r * half + i] = c;
      (*sin_out)[(std::size_t)r * half + i] = s;
    }
  }
}

bool
check_image_size(int width, int height, std::string* why)
{
  const int lo = std::min(width, height), hi = std::max(width, height);
  if (lo < kMinImageSide || hi > kMaxImageSide ||
      (std::int64_t)width * height > kMaxImagePixels ||
      (double)hi > kMaxAspectRatio * (double)lo) {
    if (why) {
      *why = std::to_string(width) + "x" + std::to_string(height) +
             " is outside the sizes the model takes: each side 256 to 8192"
             " pixels, at most 4096^2 pixels in all, an aspect ratio of at"
             " most 6:1";
    }
    return false;
  }
  return true;
}

void
snap_reference_size(int width, int height, int* out_w, int* out_h)
{
  const double scale = std::min(
      1.0, std::sqrt((double)kMaxReferencePixels /
                     (double)((double)width * (double)height)));
  const int q = kRefTokenPixels;
  // Python's int() truncates toward zero; the sides are positive.
  *out_w = std::max(q, (int)((double)width * scale) / q * q);
  *out_h = std::max(q, (int)((double)height * scale) / q * q);
}

// ---- the schedule ------------------------------------------------------

double
probit(double u)
{
  if (!(u > 0.0)) { return -std::numeric_limits<double>::infinity(); }
  if (!(u < 1.0)) { return std::numeric_limits<double>::infinity(); }
  // The lower half, refined; the upper by symmetry (1 - u is exact for
  // u >= 0.5).
  const bool upper = u > 0.5;
  const double p = upper ? 1.0 - u : u;
  // Acklam's rational start (rel. error ~1e-9) ...
  static const double a[6] = {-3.969683028665376e+01, 2.209460984245205e+02,
                              -2.759285104469687e+02, 1.383577518672690e+02,
                              -3.066479806614716e+01, 2.506628277459239e+00};
  static const double b[5] = {-5.447609879822406e+01, 1.615858368580409e+02,
                              -1.556989798598866e+02, 6.680131188771972e+01,
                              -1.328068155288572e+01};
  static const double c[6] = {-7.784894002430293e-03, -3.223964580411365e-01,
                              -2.400758277161838e+00, -2.549732539343734e+00,
                              4.374664141464968e+00,  2.938163982698783e+00};
  static const double d[4] = {7.784695709041462e-03, 3.224671290700398e-01,
                              2.445134137142996e+00, 3.754408661907416e+00};
  double x;
  if (p < 0.02425) {
    const double q = std::sqrt(-2.0 * std::log(p));
    x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q +
         c[5]) /
        ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
  } else {
    const double q = p - 0.5, r = q * q;
    x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r +
         a[5]) * q /
        (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0);
  }
  // ... then Halley's steps on Phi(x) = p, Phi through erfc (accurate
  // in the lower tail, where x < 0).
  for (int it = 0; it < 3; ++it) {
    const double e = 0.5 * std::erfc(-x / std::sqrt(2.0)) - p;
    const double uu = e * std::sqrt(2.0 * M_PI) * std::exp(0.5 * x * x);
    x = x - uu / (1.0 + 0.5 * x * uu);
  }
  return upper ? -x : x;
}

double
schedule_mean(int height, int width, double mu, double alpha)
{
  return mu + alpha * std::log(((double)height * (double)width) /
                               (512.0 * 512.0));
}

float
logit_normal_time(double u, double mean, double std_)
{
  const double z = probit(u);
  const double y = mean + std_ * z;
  // 1 - expit(y); expit(+-inf) is 1 / 0.
  double t;
  if (std::isinf(y)) {
    t = y > 0 ? 0.0 : 1.0;
  } else {
    t = 1.0 - 1.0 / (1.0 + std::exp(-y));
  }
  const double t_min = 1.0 / (1.0 + std::exp(0.5 * 18.0));
  const double t_max = 1.0 / (1.0 + std::exp(0.5 * -15.0));
  t = std::min(std::max(t, t_min), t_max);
  return (float)t;
}

namespace {

// torch.linspace(start, end, n) in f32 on arm64: the two-sided formula,
// each node one fused multiply-add (see moss-image's twin).
std::vector<float>
linspace_f32_(float start, float end, int n)
{
  std::vector<float> out((std::size_t)std::max(n, 0));
  if (n <= 0) { return out; }
  if (n == 1) { out[0] = start; return out; }
  const float step = (end - start) / (float)(n - 1);
  const int halfway = n / 2;
  for (int i = 0; i < n; ++i) {
    out[(std::size_t)i] =
        i < halfway ? std::fma(step, (float)i, start)
                    : std::fma(-step, (float)(n - i - 1), end);
  }
  return out;
}

}  // namespace

std::vector<Step>
schedule(int steps, int height, int width, double mu, double std_,
         double alpha)
{
  std::vector<Step> out;
  if (steps <= 0) { return out; }
  const double mean = schedule_mean(height, width, mu, alpha);
  const std::vector<float> u = linspace_f32_(0.0f, 1.0f, steps + 1);
  std::vector<float> T((std::size_t)steps + 1);
  for (int i = 0; i <= steps; ++i) {
    T[(std::size_t)i] = logit_normal_time((double)u[(std::size_t)i], mean,
                                          std_);
  }
  for (int i = steps - 1; i >= 0; --i) {
    out.push_back({T[(std::size_t)i + 1], T[(std::size_t)i]});
  }
  return out;
}

// ---- packings --------------------------------------------------------------

void
tokens_to_patchified(const float* tokens, int gh, int gw, float* out)
{
  const std::size_t plane = (std::size_t)gh * gw;
  for (int i = 0; i < gh; ++i) {
    for (int j = 0; j < gw; ++j) {
      const float* t = tokens + ((std::size_t)i * gw + j) * kTokenDim;
      for (int py = 0; py < kPatch; ++py) {
        for (int px = 0; px < kPatch; ++px) {
          for (int c = 0; c < kAeChannels; ++c) {
            const int f = (py * kPatch + px) * kAeChannels + c;
            const int cc = c * kPatch * kPatch + py * kPatch + px;
            out[(std::size_t)cc * plane + (std::size_t)i * gw + j] = t[f];
          }
        }
      }
    }
  }
}

void
patchified_to_tokens(const float* lat, int gh, int gw, float* tokens)
{
  const std::size_t plane = (std::size_t)gh * gw;
  for (int i = 0; i < gh; ++i) {
    for (int j = 0; j < gw; ++j) {
      float* t = tokens + ((std::size_t)i * gw + j) * kTokenDim;
      for (int py = 0; py < kPatch; ++py) {
        for (int px = 0; px < kPatch; ++px) {
          for (int c = 0; c < kAeChannels; ++c) {
            const int f = (py * kPatch + px) * kAeChannels + c;
            const int cc = c * kPatch * kPatch + py * kPatch + px;
            t[f] = lat[(std::size_t)cc * plane + (std::size_t)i * gw + j];
          }
        }
      }
    }
  }
}

void
patchified_to_ref_tokens(const float* lat, int h2, int w2, float* tokens)
{
  const int g = kRefPatch / kPatch;                 // 2
  const int gh = h2 / g, gw = w2 / g;
  const std::size_t plane = (std::size_t)h2 * w2;
  for (int gi = 0; gi < gh; ++gi) {
    for (int gj = 0; gj < gw; ++gj) {
      float* t = tokens + ((std::size_t)gi * gw + gj) * kRefTokenDim;
      for (int py = 0; py < kRefPatch; ++py) {
        for (int px = 0; px < kRefPatch; ++px) {
          const int y = gi * kRefPatch + py, x = gj * kRefPatch + px;
          const int i = y / kPatch, j = x / kPatch;
          const int py2 = y % kPatch, px2 = x % kPatch;
          for (int c = 0; c < kAeChannels; ++c) {
            const int f = (py * kRefPatch + px) * kAeChannels + c;
            const int cc = c * kPatch * kPatch + py2 * kPatch + px2;
            t[f] = lat[(std::size_t)cc * plane + (std::size_t)i * w2 + j];
          }
        }
      }
    }
  }
}

}  // namespace ideogram46
}  // namespace genai
}  // namespace vpipe
