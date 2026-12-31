#include "stages/vision/face-stitch.h"

#include <algorithm>
#include <cmath>
#include <cstddef>

#include <dispatch/dispatch.h>

namespace vpipe {
namespace face {

namespace {

constexpr double kPi = 3.14159265358979323846;

// Impact Pack's tensor_gaussian_blur_mask on [h, w]: separable, edges
// replicated, the kernel in float as torch's.
void
blur(std::vector<float>& m, int h, int w, int feather)
{
  if (feather <= 0) {
    return;
  }
  int k = 2 * feather + 1;
  const int shortest = std::min(h, w);
  if (shortest <= k) {
    k = std::max(3, (shortest / 2) | 1);
  }
  const double sigma = std::max(k / 6.0, 0.5);
  std::vector<float> g((std::size_t)k);
  float sum = 0;
  for (int i = 0; i < k; ++i) {
    const float x = (float)(i - k / 2);
    g[i] = std::exp(-(x * x) / (float)(2 * sigma * sigma));
    sum += g[i];
  }
  for (auto& v : g) {
    v /= sum;
  }
  const int pad = k / 2;
  std::vector<float> t(m.size());
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      float s = 0;
      for (int i = 0; i < k; ++i) {
        const int xx = std::clamp(x + i - pad, 0, w - 1);
        s += m[(std::size_t)y * w + xx] * g[i];
      }
      t[(std::size_t)y * w + x] = s;
    }
  }
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      float s = 0;
      for (int i = 0; i < k; ++i) {
        const int yy = std::clamp(y + i - pad, 0, h - 1);
        s += t[(std::size_t)yy * w + x] * g[i];
      }
      m[(std::size_t)y * w + x] = s;
    }
  }
}

// torch's grid_sample, bilinear, zeros padding, align_corners false, at
// pixel coordinates (px, py) of a [h, w] plane.
inline float
bilinear_zeros(const float* p, int w, int h, float px, float py)
{
  const float fx0 = std::floor(px), fy0 = std::floor(py);
  const int x0 = (int)fx0, y0 = (int)fy0;
  const float ax = px - fx0, ay = py - fy0;
  const auto at = [&](int x, int y) {
    return x >= 0 && x < w && y >= 0 && y < h ? p[(std::size_t)y * w + x]
                                              : 0.0f;
  };
  return at(x0, y0) * (1 - ax) * (1 - ay) + at(x0 + 1, y0) * ax * (1 - ay) +
         at(x0, y0 + 1) * (1 - ax) * ay + at(x0 + 1, y0 + 1) * ax * ay;
}

}  // namespace

int
canvas_feather(const Plan& plan, int k, const StitchParams& p)
{
  if (p.feather_on_canvas) {
    return p.feather;
  }
  const double bh = plan.boxes[k].h;
  // Python's round: half to even.
  int f = (int)std::nearbyint(p.feather *
                              (plan.canvas_h / std::max(bh, 1.0)));
  return std::max(1, std::min(f, plan.canvas_h / 3));
}

std::vector<float>
paste_mask(const Plan& plan, int k, const StitchParams& p)
{
  const int cw = plan.canvas_w, ch = plan.canvas_h;
  const int f = canvas_feather(plan, k, p);
  std::vector<float> m((std::size_t)cw * ch, 0.0f);
  if (p.region == Region::kFullCrop) {
    std::fill(m.begin(), m.end(), 1.0f);
    const int ff = std::max(0, std::min(f, std::min(ch, cw) / 2 - 1));
    if (ff <= 0) {
      return m;
    }
    // linspace(0, pi, ff + 2)[1:-1], ramp 0.5 - 0.5 cos, in float.
    std::vector<float> ramp((std::size_t)ff);
    for (int i = 0; i < ff; ++i) {
      const float t = (float)(kPi * (i + 1) / (ff + 1));
      ramp[i] = 0.5f - 0.5f * std::cos(t);
    }
    for (int y = 0; y < ch; ++y) {
      for (int x = 0; x < cw; ++x) {
        float v = 1.0f;
        if (y < ff) {
          v *= ramp[y];
        }
        if (y >= ch - ff) {
          v *= ramp[ch - 1 - y];
        }
        if (x < ff) {
          v *= ramp[x];
        }
        if (x >= cw - ff) {
          v *= ramp[cw - 1 - x];
        }
        m[(std::size_t)y * cw + x] = v;
      }
    }
    return m;
  }
  const Box r = k < (int)plan.face_rect.size()
                    ? plan.face_rect[k]
                    : Box{cw * 0.25, ch * 0.25, cw * 0.5, ch * 0.5};
  const double fx = r.x - p.dilation, fy = r.y - p.dilation;
  const double fwd = r.w + 2.0 * p.dilation, fhd = r.h + 2.0 * p.dilation;
  if (p.region == Region::kFaceEllipse) {
    const float ccx = (float)(fx + fwd / 2.0), ccy = (float)(fy + fhd / 2.0);
    const float rx = (float)std::max(fwd / 2.0, 1.0);
    const float ry = (float)std::max(fhd / 2.0, 1.0);
    for (int y = 0; y < ch; ++y) {
      for (int x = 0; x < cw; ++x) {
        const float dx = ((float)x - ccx) / rx, dy = ((float)y - ccy) / ry;
        m[(std::size_t)y * cw + x] = dx * dx + dy * dy <= 1.0f ? 1.0f : 0.0f;
      }
    }
  } else {
    const int x0 = std::max(0, (int)std::nearbyint(fx));
    const int y0 = std::max(0, (int)std::nearbyint(fy));
    const int x1 = std::min(cw, (int)std::nearbyint(fx + fwd));
    const int y1 = std::min(ch, (int)std::nearbyint(fy + fhd));
    for (int y = y0; y < y1; ++y) {
      for (int x = x0; x < x1; ++x) {
        m[(std::size_t)y * cw + x] = 1.0f;
      }
    }
  }
  blur(m, ch, cw, f);
  for (auto& v : m) {
    v = std::clamp(v, 0.0f, 1.0f);
  }
  return m;
}

double
frame_weight(const Plan& plan, int k, const StitchParams& p)
{
  double w = p.blend;
  if (p.undetected == Undetected::kFadeOut) {
    if (k < (int)plan.weights.size()) {
      w *= plan.weights[k];
    }
  } else if (p.undetected == Undetected::kSkip) {
    if (k < (int)plan.detected.size()) {
      w *= plan.detected[k] ? 1.0 : 0.0;
    }
  }
  return w;
}

bool
prepare_mask(const Plan& plan, int k, float* m)
{
  const int cw = plan.canvas_w, ch = plan.canvas_h;
  const std::size_t n = (std::size_t)cw * ch;
  bool any = false;
  for (std::size_t i = 0; i < n; ++i) {
    m[i] = m[i] > 0.5f ? 1.0f : 0.0f;
    any = any || m[i] > 0.0f;
  }
  if (any) {
    return true;
  }
  const Box r = k < (int)plan.face_rect.size()
                    ? plan.face_rect[k]
                    : Box{cw * 0.25, ch * 0.25, cw * 0.5, ch * 0.5};
  const int x0 = std::max(0, (int)r.x), y0 = std::max(0, (int)r.y);
  const int x1 = std::min(cw, (int)(r.x + r.w));
  const int y1 = std::min(ch, (int)(r.y + r.h));
  for (int y = y0; y < y1; ++y) {
    for (int x = x0; x < x1; ++x) {
      m[(std::size_t)y * cw + x] = 1.0f;
    }
  }
  return false;
}

int
mask_smooth_window(int crops, int smooth)
{
  if (smooth <= 1 || crops <= 2) {
    return 0;
  }
  const int w = std::min(smooth | 1, crops % 2 ? crops : crops - 1);
  return w >= 3 ? w : 0;
}

std::vector<float>
given_paste_mask(const Plan& plan, int k, const StitchParams& p,
                 const float* given)
{
  const int cw = plan.canvas_w, ch = plan.canvas_h;
  std::vector<float> m(given, given + (std::size_t)cw * ch);
  if (p.dilation > 0) {
    // F.max_pool2d(k = 2 d + 1, stride 1, padding d): separable, the
    // window clipped at the edges (its padding is -inf).
    const int d = p.dilation;
    std::vector<float> t(m.size());
    for (int y = 0; y < ch; ++y) {
      for (int x = 0; x < cw; ++x) {
        float v = 0.0f;
        for (int j = std::max(0, x - d); j <= std::min(cw - 1, x + d); ++j) {
          v = std::max(v, m[(std::size_t)y * cw + j]);
        }
        t[(std::size_t)y * cw + x] = v;
      }
    }
    for (int y = 0; y < ch; ++y) {
      for (int x = 0; x < cw; ++x) {
        float v = 0.0f;
        for (int i = std::max(0, y - d); i <= std::min(ch - 1, y + d); ++i) {
          v = std::max(v, t[(std::size_t)i * cw + x]);
        }
        m[(std::size_t)y * cw + x] = v;
      }
    }
  }
  blur(m, ch, cw, canvas_feather(plan, k, p));
  for (auto& v : m) {
    v = std::clamp(v, 0.0f, 1.0f);
  }
  return m;
}

void
composite(const Plan& plan, int k, const StitchParams& p,
          const float* patch, float* base, const float* given)
{
  const int W = plan.src_w, H = plan.src_h;
  const int cw = plan.canvas_w, ch = plan.canvas_h;
  const std::vector<float> mc = given != nullptr
                                    ? given_paste_mask(plan, k, p, given)
                                    : paste_mask(plan, k, p);
  const Box& b = plan.boxes[k];
  // The inverse affine (theta in float, as torch.empty(..., float32)).
  const float a = (float)(W / b.w), tx = (float)((W - 2.0 * b.x) / b.w - 1);
  const float d = (float)(H / b.h), ty = (float)((H - 2.0 * b.y) / b.h - 1);
  // Only the crop's pixels (and one around) can be touched.
  const int x0 = std::max(0, (int)std::floor(b.x) - 2);
  const int y0 = std::max(0, (int)std::floor(b.y) - 2);
  const int x1 = std::min(W, (int)std::ceil(b.x + b.w) + 2);
  const int y1 = std::min(H, (int)std::ceil(b.y + b.h) + 2);
  const int rw = std::max(0, x1 - x0), rh = std::max(0, y1 - y0);
  const std::size_t rn = (std::size_t)rw * rh;
  std::vector<float> m(rn), pt(3 * rn);
  const std::size_t cplane = (std::size_t)cw * ch;
  const float* mcp = mc.data();
  float* mp = m.data();
  float* ptp = pt.data();
  dispatch_apply((std::size_t)rh, DISPATCH_APPLY_AUTO, ^(std::size_t r) {
    const int y = y0 + (int)r;
    const float gy0 = H > 1 ? -1.0f + 2.0f * (float)y / (float)(H - 1) : 0.0f;
    const float gy = gy0 * (float)(H - 1) / (float)H;
    const float vy = ((d * gy + ty) + 1.0f) * (float)ch;
    const float py = (vy - 1.0f) / 2.0f;
    for (int x = x0; x < x1; ++x) {
      const float gx0 =
          W > 1 ? -1.0f + 2.0f * (float)x / (float)(W - 1) : 0.0f;
      const float gx = gx0 * (float)(W - 1) / (float)W;
      const float ux = ((a * gx + tx) + 1.0f) * (float)cw;
      const float px = (ux - 1.0f) / 2.0f;
      const std::size_t at = r * rw + (std::size_t)(x - x0);
      mp[at] = std::clamp(bilinear_zeros(mcp, cw, ch, px, py), 0.0f, 1.0f);
      for (int c = 0; c < 3; ++c) {
        ptp[c * rn + at] = bilinear_zeros(patch + c * cplane, cw, ch, px, py);
      }
    }
  });
  const std::size_t plane = (std::size_t)W * H;
  const auto base_at = [&](int c, std::size_t at) -> float& {
    const std::size_t y = at / rw, x = at % rw;
    return base[c * plane + (y0 + y) * (std::size_t)W + x0 + x];
  };
  if (p.colour_match > 0.0) {
    double wsum = 0;
    for (std::size_t i = 0; i < rn; ++i) {
      wsum += m[i];
    }
    wsum = std::max(wsum, 1e-6);
    for (int c = 0; c < 3; ++c) {
      double bmu = 0, pmu = 0;
      for (std::size_t i = 0; i < rn; ++i) {
        bmu += base_at(c, i) * (double)m[i];
        pmu += pt[c * rn + i] * (double)m[i];
      }
      bmu /= wsum;
      pmu /= wsum;
      double bv = 0, pv = 0;
      for (std::size_t i = 0; i < rn; ++i) {
        const double db = base_at(c, i) - bmu, dp = pt[c * rn + i] - pmu;
        bv += db * db * m[i];
        pv += dp * dp * m[i];
      }
      const double bsd = std::max(std::sqrt(bv / wsum), 1e-6);
      const double psd = std::max(std::sqrt(pv / wsum), 1e-6);
      for (std::size_t i = 0; i < rn; ++i) {
        const double v = pt[c * rn + i];
        const double adj = (v - pmu) * (bsd / psd) + bmu;
        pt[c * rn + i] = (float)std::clamp(
            v + (adj - v) * p.colour_match, 0.0, 1.0);
      }
    }
  }
  const float w = (float)frame_weight(plan, k, p);
  for (int c = 0; c < 3; ++c) {
    for (std::size_t i = 0; i < rn; ++i) {
      const float mm = m[i] * w;
      float& bv = base_at(c, i);
      bv = (1.0f - mm) * bv + mm * pt[c * rn + i];
    }
  }
}

}  // namespace face
}  // namespace vpipe
