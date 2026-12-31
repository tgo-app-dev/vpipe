// er_sde (generative-models/krea2/er-sde.h) against ComfyUI's own
// sample_er_sde, driven with a toy flow model and recorded noise
// (scratchpad golden.py: x0 = tanh(x W^T) / 2 + c (1 - sigma), shift 12;
// cases noisy -- a first sigma of 1, offset --, quiet -- s_noise 0, a
// refine's grid -- and short). VPIPE_ER_SDE_GOLDEN = its output dir.
// FlowSampler's `er_sde` is checked on the noise-free case (its noise is
// its own stream).

#include "minitest.h"

#include "common/flex-data.h"
#include "generative-models/krea2/er-sde.h"
#include "generative-models/krea2/flow-sampler.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace vpipe;

namespace {

template <typename T>
std::vector<T>
read_raw(const std::string& path)
{
  std::ifstream f(path, std::ios::binary);
  std::vector<char> b((std::istreambuf_iterator<char>(f)), {});
  std::vector<T> v(b.size() / sizeof(T));
  std::memcpy(v.data(), b.data(), v.size() * sizeof(T));
  return v;
}

struct Toy {
  int n = 0;
  std::vector<double> W, c;
  // ComfyUI's model in float, as torch computes it.
  std::vector<float>
  x0(const std::vector<float>& x, float sigma) const
  {
    std::vector<float> y((std::size_t)n);
    for (int i = 0; i < n; ++i) {
      float acc = 0.0f;
      for (int k = 0; k < n; ++k) {
        acc += x[(std::size_t)k] * (float)W[(std::size_t)i * n + k];
      }
      y[(std::size_t)i] = std::tanh(acc) * 0.5f +
                          (float)c[(std::size_t)i] * (1.0f - sigma);
    }
    return y;
  }
};

double
rel(const std::vector<float>& a, const std::vector<float>& b)
{
  double num = 0, den = 0;
  for (std::size_t k = 0; k < a.size(); ++k) {
    num += ((double)a[k] - b[k]) * ((double)a[k] - b[k]);
    den += (double)b[k] * b[k];
  }
  return std::sqrt(num / (den > 0 ? den : 1));
}

}  // namespace

TEST(er_sde, steps_as_comfyui)
{
  const char* g = std::getenv("VPIPE_ER_SDE_GOLDEN");
  if (g == nullptr) {
    std::printf("  VPIPE_ER_SDE_GOLDEN unset: skipped\n");
    return;
  }
  const std::string root = g;
  Toy toy;
  toy.W = read_raw<double>(root + "/W.f64");
  toy.c = read_raw<double>(root + "/c.f64");
  toy.n = (int)toy.c.size();
  ASSERT_TRUE(toy.n > 0 && toy.W.size() == (std::size_t)toy.n * toy.n);
  for (const char* name : {"noisy", "quiet", "short"}) {
    const std::string d = root + "/" + name;
    std::ifstream mf(d + "/meta.json");
    std::stringstream ss;
    ss << mf.rdbuf();
    const FlexData meta = FlexData::from_json(ss.str());
    const auto mo = meta.as_object();
    std::vector<double> sig;
    const FlexData sa = mo.at("sigmas");
    for (const auto& v : sa.as_array()) { sig.push_back(v.as_real(0)); }
    const double s_noise = mo.at("s_noise").as_real(0);
    std::vector<float> x = read_raw<float>(d + "/x.f32");
    const std::vector<float> want = read_raw<float>(d + "/y.f32");
    const std::vector<float> noise = read_raw<float>(d + "/noise.f32");
    const std::size_t n = (std::size_t)toy.n;

    // ComfyUI's sigmas are float32; its offset sigma too.
    std::vector<double> sg;
    for (double s : sig) { sg.push_back((double)(float)s); }
    sg = genai::er_sde_offset_first(std::move(sg), 12.0);
    for (double& s : sg) { s = (double)(float)s; }
    genai::ErSdeStepper er;
    std::size_t draw = 0;
    for (int i = 0; i + 1 < (int)sg.size(); ++i) {
      const std::vector<float> x0 = toy.x0(x, (float)sg[(std::size_t)i]);
      const bool noisy = sg[(std::size_t)i + 1] > 0 && s_noise > 0;
      ASSERT_TRUE(er.step(i, sg, x.data(), x0.data(),
                          noisy ? noise.data() + draw * n : nullptr, n,
                          s_noise));
      if (noisy) { ++draw; }
    }
    const double r = rel(x, want);
    std::printf("  %s: %zu steps, %zu draws, rel-L2 %.3e from ComfyUI\n",
                name, sg.size() - 1, draw, r);
    EXPECT_TRUE(r < 1e-5);

    if (s_noise == 0.0) {
      // FlowSampler's er_sde on the schedule as run.
      genai::FlowSamplerSpec sp;
      sp.method = "er_sde";
      sp.s_noise = 0.0;
      genai::FlowSchedulerSpec sc;
      sc.run_sigmas = sig;
      sc.shift = 12.0;
      sc.shift_type = "linear";
      genai::FlowSampler fs(sp, sc);
      fs.reset();
      std::vector<float> y = read_raw<float>(d + "/x.f32");
      const genai::FlowSampler::DenoiseFn fn =
          [&](const std::vector<float>& xx, double s) {
            const std::vector<float> x0 = toy.x0(xx, (float)s);
            std::vector<float> v(xx.size());
            for (std::size_t k = 0; k < xx.size(); ++k) {
              v[k] = (float)(((double)xx[k] - x0[k]) / s);
            }
            return v;
          };
      for (int i = 0; i < fs.steps(); ++i) { fs.step(i, y, fn); }
      const double rf = rel(y, want);
      std::printf("  %s via FlowSampler: rel-L2 %.3e\n", name, rf);
      EXPECT_TRUE(rf < 1e-4);
    }
  }
}

// Every ComfyUI er_sde order engages: a three-step run with history
// differs from the same steps forgetting it (reset() each step).
TEST(er_sde, its_history_reaches_the_step)
{
  const std::vector<double> sg = {0.9, 0.7, 0.5, 0.3, 0.0};
  const std::size_t n = 16;
  std::vector<float> a(n, 0.5f), b(n, 0.5f);
  genai::ErSdeStepper ea, eb;
  for (int i = 0; i + 1 < (int)sg.size(); ++i) {
    std::vector<float> x0a(n), x0b(n);
    for (std::size_t k = 0; k < n; ++k) {
      x0a[k] = 0.1f * (float)k - 0.2f * (float)i + 0.3f * a[k];
      x0b[k] = 0.1f * (float)k - 0.2f * (float)i + 0.3f * b[k];
    }
    ea.step(i, sg, a.data(), x0a.data(), nullptr, n, 0.0);
    eb.reset();
    std::vector<double> one(sg.begin() + i, sg.begin() + i + 2);
    eb.step(0, one, b.data(), x0b.data(), nullptr, n, 0.0);
  }
  double d = 0;
  for (std::size_t k = 0; k < n; ++k) { d += std::fabs(a[k] - b[k]); }
  std::printf("  multistep vs first order: |diff| %.3e\n", d);
  EXPECT_TRUE(d > 1e-4);
}
