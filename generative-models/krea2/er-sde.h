#ifndef VPIPE_GENERATIVE_MODELS_KREA2_ER_SDE_H
#define VPIPE_GENERATIVE_MODELS_KREA2_ER_SDE_H

// ComfyUI's `er_sde` sampler (comfy/k_diffusion/sampling.py
// sample_er_sde: the Extended Reverse-Time SDE solver, VP ER-SDE-Solver-3,
// arXiv 2309.06169) for a FLOW model (CONST model sampling), restated:
// one model evaluation a step, from the clean estimates of up to the last
// three steps, then fresh noise.
//
//   lambda = sigma / (1 - sigma), alpha = 1 - sigma,
//   r = s(lambda_t) / s(lambda_s), s(x) = x (e^(x^0.3) + 10),
//   x = (alpha_t / alpha_s) r x + alpha_t (1 - r) x0
//     [+ alpha_t (dt + S s(lambda_t)) d1]           (stage 2)
//     [+ alpha_t (dt^2 / 2 + S_u s(lambda_t)) d2]   (stage 3)
//     + alpha_t s_noise sqrt(lambda_t^2 - lambda_s^2 r^2) noise,
//
// S and S_u the integrals over 200 points ComfyUI sums; the last step
// lands on x0. A first sigma of 1 has no lambda: ComfyUI offsets it to
// the sigma of 1e-4 of the schedule (er_sde_offset_first).
//
// Used by FlowSampler (every family stepping through it) and MiniMax-H3's
// loop (each modality on its own sigmas). The noise is the caller's
// (ComfyUI draws torch.randn; ours is each caller's own stream).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace vpipe {
namespace genai {

// ModelSamplingDiscreteFlow.percent_to_sigma(1e-4) at `shift`, in place
// of a first sigma >= 1.
inline std::vector<double>
er_sde_offset_first(std::vector<double> sigmas, double shift)
{
  if (sigmas.size() > 1 && sigmas[0] >= 1.0) {
    const double t = 1.0 - 1e-4;
    sigmas[0] = shift * t / (1.0 + (shift - 1.0) * t);
  }
  return sigmas;
}

class ErSdeStepper {
public:
  void
  reset()
  {
    _old.clear();
    _old_d.clear();
  }

  // Step i over `sigmas` (offset already, terminal 0 included): `x` the
  // state, updated in place; `x0` the model's clean estimate at sigma[i];
  // `noise` a standard normal draw (may be null on the last step, or for
  // no noise). Returns false for a bad index.
  bool
  step(int i, const std::vector<double>& sigmas, float* x, const float* x0,
       const float* noise, std::size_t n, double s_noise = 1.0,
       int max_stage = 3)
  {
    if (i < 0 || (std::size_t)i + 1 >= sigmas.size()) {
      return false;
    }
    const int stage = std::min(max_stage, i + 1);
    const double ss = sigmas[(std::size_t)i];
    const double st = sigmas[(std::size_t)i + 1];
    if (st == 0.0) {
      for (std::size_t k = 0; k < n; ++k) {
        x[k] = x0[k];
      }
      remember_(x0, n, nullptr);
      return true;
    }
    const double ls = lam_(ss), lt = lam_(st);
    const double alpha_s = ss / ls, alpha_t = st / lt;
    const double r_alpha = alpha_t / alpha_s;
    const double r = scale_(lt) / scale_(ls);
    const double ca = r_alpha * r, cb = alpha_t * (1.0 - r);
    for (std::size_t k = 0; k < n; ++k) {
      x[k] = (float)(ca * x[k] + cb * x0[k]);
    }
    std::vector<float> d;
    if (stage >= 2 && _old.size() == n) {
      const double dt = lt - ls;
      const double step = -dt / kPoints;
      double s = 0, su = 0;
      for (int p = 0; p < (int)kPoints; ++p) {
        const double pos = lt + p * step;
        s += 1.0 / scale_(pos);
        su += (pos - ls) / scale_(pos);
      }
      s *= step;
      su *= step;
      const double lp = lam_(sigmas[(std::size_t)i - 1]);
      d.resize(n);
      const double inv1 = 1.0 / (ls - lp);
      for (std::size_t k = 0; k < n; ++k) {
        d[k] = (float)((x0[k] - _old[k]) * inv1);
      }
      const double c2 = alpha_t * (dt + s * scale_(lt));
      for (std::size_t k = 0; k < n; ++k) {
        x[k] = (float)(x[k] + c2 * d[k]);
      }
      if (stage >= 3 && _old_d.size() == n) {
        const double lpp = lam_(sigmas[(std::size_t)i - 2]);
        const double inv2 = 1.0 / ((ls - lpp) / 2.0);
        const double c3 = alpha_t * (dt * dt / 2.0 + su * scale_(lt));
        for (std::size_t k = 0; k < n; ++k) {
          const double u = (d[k] - _old_d[k]) * inv2;
          x[k] = (float)(x[k] + c3 * u);
        }
      }
    }
    if (noise != nullptr && s_noise > 0.0) {
      double v = lt * lt - ls * ls * r * r;
      v = std::isnan(v) || v < 0.0 ? 0.0 : std::sqrt(v);
      const double cn = alpha_t * s_noise * v;
      for (std::size_t k = 0; k < n; ++k) {
        x[k] = (float)(x[k] + cn * noise[k]);
      }
    }
    remember_(x0, n, d.empty() ? nullptr : &d);
    return true;
  }

private:
  static constexpr double kPoints = 200.0;
  static double lam_(double sigma) { return sigma / (1.0 - sigma); }
  static double
  scale_(double x)
  {
    return x * (std::exp(std::pow(x, 0.3)) + 10.0);
  }
  void
  remember_(const float* x0, std::size_t n, std::vector<float>* d)
  {
    _old.assign(x0, x0 + n);
    if (d != nullptr) {
      _old_d = std::move(*d);
    }
  }

  std::vector<float> _old, _old_d;
};

}  // namespace genai
}  // namespace vpipe

#endif
