// SAM 3 (facebook/sam3): the detector's image path -- the tokenizer, the
// processor's resize, every stage of a forward against the reference.
//
// Goldens come from tools/dump_sam3_golden.py (transformers' Sam3Model, its
// fp32 run on the CPU the truth, its bf16 run the bar): VPIPE_SAM3_GOLDEN
// names a dir of cases (or a case), each with meta.json, picture.npy,
// pixel_values.npy, input_ids.npy, attention_mask.npy and f32/ + bf16/.
// VPIPE_SAM3_TEST_MODEL_PATH is the release's folder.

#include "minitest.h"
#include "pose-stage-harness.h"

#include "apple-silicon/metal-compute/metal-compute.h"
#include "common/flex-bag.h"
#include "common/flex-data.h"
#include "common/job.h"
#include "common/session.h"
#include "common/vpipe-format.h"
#include "generative-models/relayvsr/relayvsr-ops.h"
#include "generative-models/sam3/metal-sam3.h"
#include "generative-models/sam3/sam3-tokenizer.h"
#include "generative-models/generative-model-manager.h"
#include "generative-models/weight-set.h"
#include "interfaces/session-services-intf.h"
#include "pipeline/pipeline-runtime.h"
#include "pipeline/pipeline.h"
#include "pipeline/runtime-context.h"
#include "pipeline/typed-stage.h"
#include "stages/model-detect.h"
#include "stages/vision/segment-family.h"
#include "stages/vision/segment-stage.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <thread>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <functional>
#include <string>
#include <vector>

using namespace vpipe;
using namespace vpipe::pose_test;
using genai::MetalSam3;
using metal_compute::MetalCompute;
namespace fs = std::filesystem;

namespace {

const char*
env_(const char* k)
{
  const char* v = std::getenv(k);
  return v != nullptr && *v != '\0' ? v : nullptr;
}

// A little-endian .npy (version 1 / 2) of u1, i4 or f4, C order.
struct Npy {
  std::vector<int> shape;
  std::string dtype;
  std::vector<std::uint8_t> raw;
  std::size_t n = 0;
  float f(std::size_t i) const
  {
    if (dtype == "u1") { return raw[i]; }
    if (dtype == "i4") {
      std::int32_t v;
      std::memcpy(&v, raw.data() + i * 4, 4);
      return (float)v;
    }
    float v;
    std::memcpy(&v, raw.data() + i * 4, 4);
    return v;
  }
  std::vector<float> floats() const
  {
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) { v[i] = f(i); }
    return v;
  }
};

bool
read_npy_(const fs::path& p, Npy* out)
{
  std::ifstream f(p, std::ios::binary);
  if (!f) { return false; }
  char magic[8];
  f.read(magic, 8);
  if (std::memcmp(magic, "\x93NUMPY", 6) != 0) { return false; }
  std::uint32_t hl = 0;
  if (magic[6] == 1) {
    std::uint16_t h16 = 0;
    f.read(reinterpret_cast<char*>(&h16), 2);
    hl = h16;
  } else {
    f.read(reinterpret_cast<char*>(&hl), 4);
  }
  std::string hdr(hl, '\0');
  f.read(hdr.data(), hl);
  const auto d = hdr.find("'descr': '");
  out->dtype = hdr.substr(d + 11, 2);
  if (out->dtype != "u1" && out->dtype != "f4" && out->dtype != "i4") {
    return false;
  }
  const auto s0 = hdr.find('(', hdr.find("'shape'"));
  const auto s1 = hdr.find(')', s0);
  const std::string sh = hdr.substr(s0 + 1, s1 - s0 - 1);
  out->shape.clear();
  out->n = 1;
  std::size_t pos = 0;
  while (pos < sh.size()) {
    while (pos < sh.size() && (sh[pos] == ' ' || sh[pos] == ',')) { ++pos; }
    if (pos >= sh.size()) { break; }
    const int v = std::atoi(sh.c_str() + pos);
    out->shape.push_back(v);
    out->n *= (std::size_t)v;
    while (pos < sh.size() && sh[pos] != ',') { ++pos; }
  }
  out->raw.resize(out->n * (out->dtype == "u1" ? 1 : 4));
  f.read(reinterpret_cast<char*>(out->raw.data()),
         (std::streamsize)out->raw.size());
  return (std::size_t)f.gcount() == out->raw.size();
}

std::vector<fs::path>
cases_()
{
  std::vector<fs::path> out;
  const char* g = env_("VPIPE_SAM3_GOLDEN");
  if (g == nullptr) { return out; }
  std::error_code ec;
  if (fs::exists(fs::path(g) / "meta.json", ec)) {
    out.emplace_back(g);
    return out;
  }
  for (const auto& e : fs::directory_iterator(g, ec)) {
    if (fs::exists(e.path() / "meta.json", ec)) { out.push_back(e.path()); }
  }
  std::sort(out.begin(), out.end());
  return out;
}

double
rel_l2_(const std::vector<float>& a, const std::vector<float>& ref)
{
  if (a.size() != ref.size() || ref.empty()) { return 1e9; }
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = (double)a[i] - (double)ref[i];
    num += d * d;
    den += (double)ref[i] * ref[i];
  }
  return std::sqrt(num / std::max(den, 1e-30));
}

std::string
tokenizer_path_()
{
  const char* m = env_("VPIPE_SAM3_TEST_MODEL_PATH");
  return m == nullptr ? std::string() : std::string(m) + "/tokenizer.json";
}

template <typename Fn>
std::size_t
device_peak_of_(MetalCompute* mc, Fn&& fn)
{
  const std::size_t base = mc->memory_budget_settled().allocated;
  std::atomic<std::size_t> peak{base};
  std::atomic<bool> done{false};
  std::thread sampler([&] {
    while (!done.load()) {
      const std::size_t a = mc->memory_budget().allocated;
      if (a > peak.load()) { peak.store(a); }
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
  });
  fn();
  done.store(true);
  sampler.join();
  const std::size_t top =
      std::max(peak.load(), mc->memory_budget().allocated);
  return top > base ? top - base : 0;
}

// Every beat a segment oport hands on.
class Sam3Sink : public TypedStage<Sam3Sink> {
public:
  static constexpr const char* kTypeName = "ut-sam3-sink";
  using TypedStage::TypedStage;
  std::vector<std::vector<std::uint8_t>> data;
  std::vector<std::vector<std::int64_t>> shapes;
  std::vector<FlexData> records;
  std::size_t booked = 0;

  Job
  process(RuntimeContext& ctx) override
  {
    auto in = co_await ctx.read(0);
    if (!in) { ctx.signal_done(); co_return; }
    if (const auto* tb = dynamic_cast<const TensorBeatPayload*>(in.get())) {
      shapes.emplace_back(tb->shape.begin(), tb->shape.end());
      data.emplace_back(tb->as_u8(), tb->as_u8() + tb->byte_size());
    } else if (const auto* fp =
                   dynamic_cast<const FlexDataPayload*>(in.get())) {
      records.push_back(fp->data);
    }
    if (auto* mgr = session()->services()->generative_model_manager()) {
      booked = std::max(booked, mgr->declared_scratch("segment:seg"));
    }
  }

  const StageSpec&
  spec() const noexcept override
  {
    static const PortSpec ip[] = {{.name = "in", .doc = "", .type = nullptr}};
    static const StageSpec s = {.type_name = kTypeName, .doc = "",
                                .display_name = "", .iports = ip};
    return s;
  }
};

}  // namespace

TEST(sam3, the_tokenizer_writes_the_reference_ids)
{
  const std::string tp = tokenizer_path_();
  if (tp.empty()) {
    std::printf("  SKIP: VPIPE_SAM3_TEST_MODEL_PATH unset\n");
    return;
  }
  std::string err;
  auto tok = genai::sam3::ClipTokenizer::load(tp, &err);
  ASSERT_TRUE(tok != nullptr);
  if (!tok) {
    std::printf("  %s\n", err.c_str());
    return;
  }
  struct Case {
    const char* text;
    std::vector<std::int32_t> ids;
  };
  const Case cs[] = {
      {"child", {49406, 2913, 49407}},
      {"person", {49406, 2533, 49407}},
      {"a red  Car!", {49406, 320, 736, 1615, 256, 49407}},
      {"Eiffel Tower", {49406, 29720, 4730, 49407}},
      {"dogs, cats & 2 birds",
       {49406, 3255, 267, 3989, 261, 273, 4337, 49407}},
      {"na\xc3\xafve caf\xc3\xa9", {49406, 1097, 35689, 563, 15304, 49407}},
      {"HELLO world's", {49406, 3306, 1002, 568, 49407}},
  };
  for (const Case& c : cs) {
    std::int32_t ids[32], mask[32];
    tok->encode(c.text, ids, mask);
    bool same = true;
    for (int i = 0; i < 32; ++i) {
      const bool real = i < (int)c.ids.size();
      const std::int32_t want = real ? c.ids[(std::size_t)i] : 49407;
      if (ids[i] != want || mask[i] != (real ? 1 : 0)) { same = false; }
    }
    if (!same) {
      std::printf("  '%s':", c.text);
      for (int i = 0; i < (int)c.ids.size() + 1; ++i) {
        std::printf(" %d", ids[i]);
      }
      std::printf("\n");
    }
    EXPECT_TRUE(same);
  }
}

TEST(sam3, the_resize_is_torchvisions)
{
  const auto cs = cases_();
  if (cs.empty()) {
    std::printf("  SKIP: VPIPE_SAM3_GOLDEN unset\n");
    return;
  }
  for (const fs::path& c : cs) {
    Npy pic, pv;
    ASSERT_TRUE(read_npy_(c / "picture.npy", &pic));
    ASSERT_TRUE(read_npy_(c / "pixel_values.npy", &pv));
    if (pic.shape.size() != 3) { continue; }
    const int h = pic.shape[1], w = pic.shape[2];
    std::vector<std::uint8_t> out((std::size_t)3 * 1008 * 1008);
    MetalSam3::resize_1008(pic.raw.data(), w, h, (std::size_t)w,
                           out.data());
    std::size_t off = 0;
    for (std::size_t i = 0; i < out.size(); ++i) {
      const float v = ((float)out[i] / 255.0f - 0.5f) / 0.5f;
      if (std::fabs(v - pv.f(i)) > 1e-6f) { ++off; }
    }
    std::printf("  %s: %zu of %zu values off\n", c.filename().c_str(), off,
                out.size());
    EXPECT_TRUE(off == 0);
  }
}

TEST(sam3, every_stage_matches_the_reference)
{
  const auto cs = cases_();
  const char* mp = env_("VPIPE_SAM3_TEST_MODEL_PATH");
  if (cs.empty() || mp == nullptr) {
    std::printf("  SKIP: VPIPE_SAM3_GOLDEN / _TEST_MODEL_PATH unset\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  ASSERT_TRUE(mc != nullptr);
  if (mc == nullptr) { return; }
  MetalSam3::Config cfg;
  std::string err;
  ASSERT_TRUE(MetalSam3::resolve(mp, &cfg, &err));
  auto m = MetalSam3::load(genai::WeightSet::open(mp, nullptr), mc,
                           cfg, &err);
  ASSERT_TRUE(m != nullptr);
  if (!m) {
    std::printf("  %s\n", err.c_str());
    return;
  }
  std::printf("  held %.1f MB, booked %.1f MB, matrix cores %d\n",
              m->held_bytes() / 1048576.0,
              MetalSam3::weight_bytes(cfg.file, -1, nullptr) / 1048576.0,
              (int)m->uses_matrix_cores());
  for (const fs::path& c : cs) {
    Npy pv, ids, am;
    ASSERT_TRUE(read_npy_(c / "pixel_values.npy", &pv));
    ASSERT_TRUE(read_npy_(c / "input_ids.npy", &ids));
    ASSERT_TRUE(read_npy_(c / "attention_mask.npy", &am));
    std::vector<std::int32_t> id(32), mk(32);
    for (int i = 0; i < 32; ++i) {
      id[(std::size_t)i] = (std::int32_t)ids.f((std::size_t)i);
      mk[(std::size_t)i] = (std::int32_t)am.f((std::size_t)i);
    }
    const std::vector<float> pvf = pv.floats();
    // Exemplar boxes, where the golden has them.
    std::vector<float> bxf;
    std::vector<std::int32_t> bl;
    Npy bxn, bln;
    if (read_npy_(c / "boxes_in.npy", &bxn) &&
        read_npy_(c / "box_labels.npy", &bln)) {
      bxf = bxn.floats();
      for (std::size_t i = 0; i < bln.n; ++i) {
        bl.push_back((std::int32_t)bln.f(i));
      }
    }
    MetalSam3::Probe pr;
    ASSERT_TRUE(m->probe(pvf.data(), id.data(), mk.data(), &pr, &err,
                         bxf.empty() ? nullptr : bxf.data(), bl.data(),
                         (int)bl.size()));
    if (!err.empty()) { std::printf("  %s\n", err.c_str()); }
    for (float& p : pr.presence) { p = std::clamp(p, -10.0f, 10.0f); }
    struct Stage {
      const char* name;
      const std::vector<float>* got;
    };
    const Stage st[] = {
        {"vit0", &pr.vit0}, {"vit", &pr.vit}, {"fpn0", &pr.fpn[0]},
        {"fpn1", &pr.fpn[1]}, {"fpn2", &pr.fpn[2]}, {"text", &pr.text},
        {"geo", &pr.geo}, {"enc", &pr.enc}, {"dec", &pr.dec}, {"ref", &pr.ref},
        {"presence", &pr.presence}, {"logits", &pr.logits},
        {"boxes", &pr.boxes}, {"masks", &pr.masks},
    };
    std::printf("  %s:\n", c.filename().c_str());
    for (const Stage& s : st) {
      Npy f32, b16;
      if (!read_npy_(c / "f32" / (std::string(s.name) + ".npy"), &f32) ||
          !read_npy_(c / "bf16" / (std::string(s.name) + ".npy"), &b16)) {
        if (!s.got->empty()) { std::printf("    %-9s no golden\n", s.name); }
        continue;
      }
      const std::vector<float> ref = f32.floats();
      const double ours = rel_l2_(*s.got, ref);
      const double bar = rel_l2_(b16.floats(), ref);
      std::printf("    %-9s %.5f (ref bf16 %.5f, %.2fx)\n", s.name, ours, bar,
                  ours / std::max(bar, 1e-12));
      EXPECT_TRUE(ours <= 1.25 * bar);
    }
  }
}

// THE FAMILY against the reference's post-processing (the picture as it
// arrives, the processor's resize inside): the same queries kept over
// 0.3, their scores and boxes, and the masks cut at 0.5 against the
// reference's on all but a sliver of pixels.
TEST(sam3, the_family_finds_the_references_instances)
{
  const auto cs = cases_();
  const char* mp = env_("VPIPE_SAM3_TEST_MODEL_PATH");
  if (cs.empty() || mp == nullptr) {
    std::printf("  SKIP: VPIPE_SAM3_GOLDEN / _TEST_MODEL_PATH unset\n");
    return;
  }
  EXPECT_TRUE(segment::family_for(mp) == &segment::sam3_family());
  Session sess;
  std::string err;
  auto r = segment::sam3_family().load(&sess, mp, segment::Accel{}, &err);
  ASSERT_TRUE(r != nullptr);
  if (!r) {
    std::printf("  %s\n", err.c_str());
    return;
  }
  std::printf("  %s\n", r->describe().c_str());
  for (const fs::path& c : cs) {
    Npy pic, kept, scores, masks;
    ASSERT_TRUE(read_npy_(c / "picture.npy", &pic));
    ASSERT_TRUE(read_npy_(c / "f32" / "kept.npy", &kept));
    ASSERT_TRUE(read_npy_(c / "f32" / "scores.npy", &scores));
    ASSERT_TRUE(read_npy_(c / "f32" / "masks_full.npy", &masks));
    std::ifstream mf(c / "meta.json");
    const FlexData meta = FlexData::from_json(mf);
    segment::Query q;
    q.prompt = bag::text(meta, "prompt");
    q.max_instances = 200;
    {
      // "x1,y1,x2,y2[,label];..." in the picture's pixels.
      const std::string bs = bag::text(meta, "boxes");
      std::stringstream ss(bs);
      std::string item;
      while (std::getline(ss, item, ';')) {
        std::vector<float> v;
        std::stringstream is(item);
        std::string t;
        while (std::getline(is, t, ',')) { v.push_back(std::stof(t)); }
        if (v.size() < 4) { continue; }
        q.boxes.push_back({v[0], v[1], v[2], v[3],
                           v.size() < 5 || v[4] != 0.0f});
      }
    }
    const int h = pic.shape[1], w = pic.shape[2];
    const std::size_t hw = (std::size_t)h * w;
    segment::Result res;
    ASSERT_TRUE(r->segment(pic.raw.data(), w, h, (std::size_t)w, q, &res,
                           &err));
    Npy b16m, b16s;
    ASSERT_TRUE(read_npy_(c / "bf16" / "masks_full.npy", &b16m));
    ASSERT_TRUE(read_npy_(c / "bf16" / "scores.npy", &b16s));
    // Each of the reference's instances against a run's: the one whose
    // mask overlaps it best, by IoU of the masks cut at 0.5.
    struct Match {
      std::size_t matched = 0;
      double worst_iou = 1.0, median = 1.0, worst = 0.0;
    };
    auto match = [&](int n, const std::function<bool(int, std::size_t)>& in,
                     const std::function<double(int)>& score) {
      Match mt;
      std::vector<double> sd;
      for (std::size_t i = 0; i < kept.n; ++i) {
        double best = 0.0;
        int bj = -1;
        for (int j = 0; j < n; ++j) {
          std::size_t both = 0, any = 0;
          for (std::size_t k = 0; k < hw; ++k) {
            const bool x = in(j, k), y = masks.raw[i * hw + k] != 0;
            both += x && y;
            any += x || y;
          }
          const double iou = any > 0 ? (double)both / (double)any : 0.0;
          if (iou > best) {
            best = iou;
            bj = j;
          }
        }
        mt.worst_iou = std::min(mt.worst_iou, best);
        if (bj < 0) { continue; }
        mt.matched += best >= 0.5;
        sd.push_back(std::fabs(score(bj) - scores.f(i)));
      }
      std::sort(sd.begin(), sd.end());
      if (!sd.empty()) {
        mt.median = sd[sd.size() / 2];
        mt.worst = sd.back();
      }
      return mt;
    };
    const Match ours = match(
        res.masks,
        [&](int j, std::size_t k) { return res.mask(j, hw)[k] > 0.5f; },
        [&](int j) { return res.segments[(std::size_t)j].score; });
    const int nb = b16m.shape[0];
    const Match bar = match(
        nb, [&](int j, std::size_t k) { return b16m.raw[j * hw + k] != 0; },
        [&](int j) { return (double)b16s.f((std::size_t)j); });
    std::printf("  %s ('%s'): %d instances, the reference %zu (its bf16 "
                "%d); matched %zu (bf16 %zu); IoU worst %.4f (bf16 %.4f); "
                "score off median %.4f / worst %.4f (bf16 %.4f / %.4f)\n",
                c.filename().c_str(), q.prompt.c_str(), res.masks, kept.n,
                nb, ours.matched, bar.matched, ours.worst_iou,
                bar.worst_iou, ours.median, ours.worst, bar.median,
                bar.worst);
    // A near-threshold instance may go either way, as it does for the
    // reference's own bf16 run.
    EXPECT_TRUE(ours.matched >= std::min(bar.matched, kept.n));
    EXPECT_TRUE(std::abs(res.masks - (int)kept.n) <=
                std::max(2, std::abs(nb - (int)kept.n)));
    EXPECT_TRUE(ours.worst_iou >= std::min(0.95, bar.worst_iou));
    EXPECT_TRUE(ours.median <= std::max(0.002, bar.median) &&
                ours.worst <= std::max(0.01, bar.worst));
  }
}

// THE SEGMENT STAGE over SAM 3: the picture through a pipeline, its masks
// the family's cut at 0.5 (u8, `output` auto: SAM 3's masks are not
// mattes), each record's label the prompt -- the config's, or a beat's
// sideband `prompt` over it; the arena booked at the picture's size while
// it runs and nothing after; the device's growth within the weights and
// the arena.
TEST(sam3, the_segment_stage_runs_sam3)
{
  const auto cs = cases_();
  const char* mp = env_("VPIPE_SAM3_TEST_MODEL_PATH");
  if (cs.empty() || mp == nullptr) {
    std::printf("  SKIP: VPIPE_SAM3_GOLDEN / _TEST_MODEL_PATH unset\n");
    return;
  }
  const fs::path c = cs[0];
  Npy pic;
  ASSERT_TRUE(read_npy_(c / "picture.npy", &pic));
  std::ifstream mf(c / "meta.json");
  const std::string prompt = bag::text(FlexData::from_json(mf), "prompt");
  const int h = pic.shape[1], w = pic.shape[2];
  const std::size_t hw = (std::size_t)h * w;
  segment::Result want;
  {
    Session ls;
    std::string err;
    auto r = segment::sam3_family().load(&ls, mp, segment::Accel{}, &err);
    ASSERT_TRUE(r != nullptr);
    if (!r) { return; }
    segment::Query q;
    q.prompt = prompt;
    ASSERT_TRUE(r->segment(pic.raw.data(), w, h, (std::size_t)w, q, &want,
                           &err));
  }
  ASSERT_TRUE(want.masks > 0 && !want.soft);
  std::vector<std::uint8_t> bin((std::size_t)want.masks * hw);
  for (int i = 0; i < want.masks; ++i) {
    const float* m = want.mask(i, hw);
    for (std::size_t k = 0; k < hw; ++k) {
      bin[(std::size_t)i * hw + k] = m[k] > 0.5f ? 255 : 0;
    }
  }
  segment::Plan plan;
  std::string perr;
  segment::Query pq;
  ASSERT_TRUE(segment::sam3_family().plan(mp, segment::Accel{}, pq, &plan,
                                          &perr));
  std::uint64_t held = 0;
  for (const auto& [f, b] : plan.weights) { held += b; }
  for (int arm = 0; arm < 2; ++arm) {
    // 0: the config's prompt; 1: another in the config, the picture's
    // own in its sideband.
    Session sess;
    MetalCompute* mc = sess.metal_compute();
    auto* mgr = sess.services()->generative_model_manager();
    auto pl = std::make_unique<Pipeline>("p", &sess);
    auto src_u = std::make_unique<PoseSource>(&sess, "src",
                                              std::vector<InEdge>{},
                                              FlexData::make_object());
    src_u->px = pic.raw;
    src_u->h = h;
    src_u->w = w;
    src_u->beats = 2;
    if (arm == 1) { src_u->prompts = {prompt}; }
    src_u->allocate_oports(2);
    auto* src = pl->insert_stage(std::move(src_u));
    FlexData cfg = FlexData::make_object();
    bag::set_text(cfg, "hf_dir", mp);
    bag::set_text(cfg, "prompt", arm == 0 ? prompt : "giraffe");
    auto* st = static_cast<SegmentStage*>(pl->insert_stage(
        std::make_unique<SegmentStage>(&sess, "seg",
                                       std::vector<InEdge>{{src, 0}},
                                       cfg)));
    Sam3Sink* sinks[5];
    for (unsigned o = 0; o < 5; ++o) {
      sinks[o] = static_cast<Sam3Sink*>(pl->insert_stage(
          std::make_unique<Sam3Sink>(&sess, fmt("sink{}", o)(),
                                     std::vector<InEdge>{{st, o}},
                                     FlexData::make_object())));
    }
    bool ok = false;
    const std::size_t grown = device_peak_of_(mc, [&] {
      PipelineRuntime rt(pl.get(), &sess);
      ok = rt.launch();
      if (ok) {
        rt.wait_idle();
        rt.stop();
      }
    });
    ASSERT_TRUE(ok);
    std::size_t off = 0;
    for (std::size_t k = 0; k < sinks[0]->data.size(); ++k) {
      const auto& s = sinks[0]->shapes[k];
      const bool shaped = s.size() == 3 && s[0] == want.masks &&
                          s[1] == h && s[2] == w;
      off += !shaped || sinks[0]->data[k] != bin;
    }
    std::size_t rec_off = 0;
    for (const FlexData& rec : sinks[4]->records) {
      const FlexData segs = rec.as_object().at("segments");
      bool good = bag::text(rec, "family", "") == "sam3" &&
                  segs.is_array() &&
                  (int)segs.as_array().size() == want.masks;
      for (int i = 0; good && i < want.masks; ++i) {
        const FlexData si = segs.as_array().at((std::size_t)i);
        const segment::Segment& ws = want.segments[(std::size_t)i];
        good = bag::text(si, "label", "") == prompt &&
               bag::integer(si, "x1", -1) == ws.x1 &&
               bag::integer(si, "y2", -1) == ws.y2;
      }
      rec_off += !good;
    }
    const std::uint64_t run = st->run_bytes(h, w);
    const std::size_t after = mgr->declared_scratch("segment:seg");
    std::printf("  segment stage (%s): %zu mask beats of %d, %zu off the "
                "runner, %zu records off; arena %.1f MB (the picture's "
                "%.1f), %.1f after; device grew %.1f MB of %.1f booked "
                "(weights %.1f); loads %d\n",
                arm == 0 ? "config prompt" : "sideband prompt",
                sinks[0]->data.size(), want.masks, off, rec_off,
                sinks[0]->booked / 1048576.0, run / 1048576.0,
                after / 1048576.0, grown / 1048576.0,
                (held + run) / 1048576.0, held / 1048576.0, st->loads());
    EXPECT_TRUE(sinks[0]->data.size() == 2 && sinks[4]->records.size() == 2);
    EXPECT_TRUE(off == 0 && rec_off == 0);
    EXPECT_TRUE(sinks[0]->booked == run && run > 0);
    EXPECT_TRUE(after == 0 && st->loads() == 1);
    EXPECT_TRUE(grown <= held + run);
  }
}

// A CHECKPOINT IS DETECTED: the release's folder (and its file) as sam3,
// in the catalogue's input / output terms.
TEST(sam3, a_checkpoint_is_detected)
{
  const char* mp = env_("VPIPE_SAM3_TEST_MODEL_PATH");
  if (mp == nullptr) {
    std::printf("  SKIP: VPIPE_SAM3_TEST_MODEL_PATH unset\n");
    return;
  }
  for (const std::string& p :
       {std::string(mp), std::string(mp) + "/model.safetensors"}) {
    const DetectedModel d = detect_model_dir(p);
    std::printf("  %s: %s (%s)\n", p.c_str(), d.model_type.c_str(),
                d.detected_by.c_str());
    EXPECT_TRUE(d.model_type == "sam3");
    EXPECT_TRUE(std::find(d.outputs.begin(), d.outputs.end(), "mask") !=
                d.outputs.end());
  }
}

// THE ACCELERATED TIERS (matrix cores; elsewhere only f16 runs): each arm
// against the reference's fp32 at the ViT's output, the DETR encoder, the
// decoder's states and the mask logits, as a multiple of the reference's
// own bf16 distance; engaged (int8 GEMMs, Sage calls); held == booked;
// a picture's device growth within scratch_bytes; ms a picture.
// VPIPE_SAM3_ACCEL_ARMS picks arms by name.
TEST(sam3, the_accelerated_tiers_hold_their_bars)
{
  const auto cs = cases_();
  const char* mp = env_("VPIPE_SAM3_TEST_MODEL_PATH");
  if (cs.empty() || mp == nullptr) {
    std::printf("  SKIP: VPIPE_SAM3_GOLDEN / _TEST_MODEL_PATH unset\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  const bool mx = mc->supports_matrix_cores();
  struct Arm {
    const char* name;
    int tier;
    bool sage, pv8;
    double bar;
    int ane = 0;      // 1 the feed-forward on the ANE, 2 and q/k/v
  };
  const Arm arms[] = {
    {"f16", -1, false, false, 1.25},
    // The Neural Engine at a pinned half (2048 of 5184 rows a layer).
    {"ane_ffn", -1, false, false, 1.25, 1},
    {"ane_ffn+qkv", -1, false, false, 1.25, 2},
    {"accurate", 0, false, false, 3.0},
    {"fast", 1, false, false, 4.0},
    {"token", 2, false, false, 4.0},
    {"token_plain", 3, false, false, 20.0},
    {"sage", -1, true, false, 3.0},
    {"sage+pv8", -1, true, true, 4.0},
    {"token+sage+pv8", 2, true, true, 6.0},
  };
  const char* only = env_("VPIPE_SAM3_ACCEL_ARMS");
  const fs::path c = cs[0];
  Npy pv, ids, am, pic;
  ASSERT_TRUE(read_npy_(c / "pixel_values.npy", &pv));
  ASSERT_TRUE(read_npy_(c / "input_ids.npy", &ids));
  ASSERT_TRUE(read_npy_(c / "attention_mask.npy", &am));
  ASSERT_TRUE(read_npy_(c / "picture.npy", &pic));
  std::vector<std::int32_t> id(32), mk(32);
  for (int i = 0; i < 32; ++i) {
    id[(std::size_t)i] = (std::int32_t)ids.f((std::size_t)i);
    mk[(std::size_t)i] = (std::int32_t)am.f((std::size_t)i);
  }
  const std::vector<float> pvf = pv.floats();
  std::ifstream mf(c / "meta.json");
  const std::string prompt = bag::text(FlexData::from_json(mf), "prompt");
  const int h = pic.shape[1], w = pic.shape[2];
  for (const Arm& a : arms) {
    if (!mx && (a.tier >= 0 || a.sage)) { continue; }
    if (only != nullptr &&
        (std::string(",") + only + ",").find(std::string(",") + a.name +
                                             ",") == std::string::npos) {
      continue;
    }
    MetalSam3::Config cfg;
    std::string err;
    ASSERT_TRUE(MetalSam3::resolve(mp, &cfg, &err));
    cfg.i8_tier = genai::relayvsr::effective_i8_tier(a.tier, mx);
    cfg.sage_attn = a.sage;
    cfg.sage_pv8 = a.pv8;
    cfg.ane_ffn = a.ane >= 1;
    cfg.ane_qkv = a.ane >= 2;
    cfg.ane_rows = a.ane > 0 ? 0.5f : 0.0f;
    const std::uint64_t booked =
        MetalSam3::weight_bytes(cfg.file, cfg.i8_tier, &err);
    {
      // Warm the pipelines first: the process's, not the model's.
      auto t = MetalSam3::load(genai::WeightSet::open(mp, nullptr), mc, cfg,
                               &err);
      ASSERT_TRUE(t != nullptr);
      MetalSam3::Probe pr;
      if (t) { t->probe(pvf.data(), id.data(), mk.data(), &pr, &err); }
    }
    auto m = MetalSam3::load(genai::WeightSet::open(mp, nullptr), mc, cfg,
                             &err);
    ASSERT_TRUE(m != nullptr);
    if (!m) { continue; }
    MetalSam3::Probe pr;
    ASSERT_TRUE(m->probe(pvf.data(), id.data(), mk.data(), &pr, &err));
    double worst = 0.0;
    std::string line;
    const std::pair<const char*, const std::vector<float>*> st[] = {
        {"vit", &pr.vit}, {"enc", &pr.enc}, {"dec", &pr.dec},
        {"masks", &pr.masks}};
    for (const auto& [name, got] : st) {
      Npy f32, b16;
      ASSERT_TRUE(read_npy_(c / "f32" / (std::string(name) + ".npy"), &f32));
      ASSERT_TRUE(read_npy_(c / "bf16" / (std::string(name) + ".npy"), &b16));
      const std::vector<float> ref = f32.floats();
      const double r = rel_l2_(*got, ref) / rel_l2_(b16.floats(), ref);
      worst = std::max(worst, r);
      line += fmt(" {} {:.2f}", name, r)();
    }
    m->release_scratch();
    MetalSam3::Output out;
    std::vector<float> masks;
    const std::size_t grew = device_peak_of_(mc, [&] {
      m->segment(pic.raw.data(), w, h, (std::size_t)w, prompt, 0.3f, 16,
                 &out, &masks, &err);
    });
    double ms = 1e30;
    for (int i = 0; i < 2; ++i) {
      const auto t0 = std::chrono::steady_clock::now();
      m->segment(pic.raw.data(), w, h, (std::size_t)w, prompt, 0.3f, 16,
                 &out, &masks, &err);
      ms = std::min(ms, std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0)
                            .count());
    }
    const std::uint64_t want = MetalSam3::scratch_bytes(cfg, 16, h, w);
    std::printf("  %-15s x the ref bf16:%s; %zu instances; int8 GEMMs %ld, "
                "Sage %ld, ANE rows %ld / %ld; held %.1f MB (booked %.1f), "
                "grew %.1f MB (booked %.1f); %.0f ms\n",
                a.name, line.c_str(), out.instances.size(), m->i8_gemms(),
                m->sage_calls(), m->ane_qkv_rows(), m->ane_rows(),
                m->held_bytes() / 1048576.0, booked / 1048576.0,
                grew / 1048576.0, want / 1048576.0, ms);
    if (a.ane > 0) {
      // Engaged, and the modules held what the plan books for them.
      EXPECT_TRUE(m->ane_rows() > 0);
      EXPECT_TRUE(a.ane < 2 || m->ane_qkv_rows() > 0);
      EXPECT_TRUE(m->ane_held_bytes() <= MetalSam3::ane_runtime_bytes(cfg));
    }
    EXPECT_TRUE(worst <= a.bar);
    EXPECT_TRUE(m->held_bytes() == booked);
    EXPECT_TRUE(grew <= want);
    EXPECT_TRUE(cfg.i8_tier < 0 || m->i8_gemms() > 0);
    EXPECT_TRUE(!a.sage || m->sage_calls() > 0);
  }
}

// ---- the tracker ----------------------------------------------------------

namespace {

std::vector<fs::path>
tracker_cases_()
{
  std::vector<fs::path> out;
  const char* g = env_("VPIPE_SAM3_TRACKER_GOLDEN");
  if (g == nullptr) { return out; }
  std::error_code ec;
  if (fs::exists(fs::path(g) / "prompts.json", ec)) {
    out.emplace_back(g);
    return out;
  }
  for (const auto& e : fs::directory_iterator(g, ec)) {
    if (fs::exists(e.path() / "prompts.json", ec)) {
      out.push_back(e.path());
    }
  }
  std::sort(out.begin(), out.end());
  return out;
}

std::vector<std::pair<int, MetalSam3::RawPrompt>>
tracker_prompts_(const fs::path& c)
{
  std::ifstream f(c / "prompts.json");
  std::stringstream ss;
  ss << f.rdbuf();
  const FlexData js = FlexData::from_json(ss.str());
  std::vector<std::pair<int, MetalSam3::RawPrompt>> out;
  const auto objs = js.as_array();
  for (std::size_t k = 0; k < objs.size(); ++k) {
    const FlexData o = objs[k];
    const FlexData pts = o.as_object().at("points");
    const FlexData lbs = o.as_object().at("labels");
    MetalSam3::RawPrompt rp;
    for (std::size_t j = 0; j < pts.as_array().size(); ++j) {
      const FlexData p = pts.as_array()[j];
      rp.push_back({(float)p.as_array()[0].as_real(),
                    (float)p.as_array()[1].as_real(),
                    (float)lbs.as_array()[j].as_real()});
    }
    out.emplace_back((int)k + 1, std::move(rp));
  }
  return out;
}

}  // namespace

// The tracker against transformers' Sam3VideoModel on each frame of the
// golden's clip: frame 0 prompted (points, a box), the rest propagated.
// Each figure against the reference's own bf16 distance from fp32.
TEST(sam3, the_tracker_matches_the_reference)
{
  const auto cs = tracker_cases_();
  const char* mp = env_("VPIPE_SAM3_TEST_MODEL_PATH");
  if (cs.empty() || mp == nullptr) {
    std::printf("  SKIP: VPIPE_SAM3_TRACKER_GOLDEN / _TEST_MODEL_PATH "
                "unset\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  ASSERT_TRUE(mc != nullptr);
  if (mc == nullptr) { return; }
  MetalSam3::Config cfg;
  std::string err;
  ASSERT_TRUE(MetalSam3::resolve(mp, &cfg, &err));
  cfg.tracker = true;
  auto m = MetalSam3::load(genai::WeightSet::open(mp, nullptr), mc, cfg,
                           &err);
  ASSERT_TRUE(m != nullptr);
  if (!m) {
    std::printf("  %s\n", err.c_str());
    return;
  }
  const std::uint64_t booked =
      MetalSam3::weight_bytes(cfg.file, -1, nullptr) +
      MetalSam3::tracker_weight_bytes(cfg.file);
  std::printf("  held %.1f MB, booked %.1f MB\n",
              m->held_bytes() / 1048576.0, booked / 1048576.0);
  ASSERT_TRUE(m->held_bytes() == booked);
  for (const fs::path& c : cs) {
    Npy pv;
    ASSERT_TRUE(read_npy_(c / "pixel_values.npy", &pv));
    const std::vector<float> pvf = pv.floats();
    const int T = (int)(pvf.size() / (3u * 1008u * 1008u));
    const auto prompts = tracker_prompts_(c);
    const int n = (int)prompts.size();
    auto tr = MetalSam3::track_begin(T);
    std::vector<MetalSam3::TrackProbe> probes((std::size_t)T);
    for (int f = 0; f < T; ++f) {
      const bool ok = m->track_probe(
          *tr, pvf.data() + (std::size_t)f * 3 * 1008 * 1008,
          f == 0 ? prompts
                 : std::vector<std::pair<int, MetalSam3::RawPrompt>>{},
          &probes[(std::size_t)f], &err);
      ASSERT_TRUE(ok);
      if (!ok) {
        std::printf("  %s\n", err.c_str());
        return;
      }
    }
    std::printf("  %s: %d frames, %d objects, memories %.1f MB\n",
                c.filename().c_str(), T, n, tr->bytes() / 1048576.0);
    auto cmp = [&](const char* name, const std::vector<float>& got,
                   double k) {
      Npy f32, b16;
      if (!read_npy_(c / "f32" / (std::string(name) + ".npy"), &f32) ||
          !read_npy_(c / "bf16" / (std::string(name) + ".npy"), &b16)) {
        std::printf("    %-10s (not in the golden)\n", name);
        return;
      }
      const std::vector<float> ref = f32.floats();
      const double ours = rel_l2_(got, ref);
      const double bar = rel_l2_(b16.floats(), ref);
      std::printf("    %-10s %.5f (ref bf16 %.5f, %.2fx)\n", name, ours, bar,
                  ours / std::max(bar, 1e-12));
      EXPECT_TRUE(ours <= k * bar + 1e-6);
    };
    const MetalSam3::TrackProbe& p0 = probes[0];
    cmp("neck0", p0.neck[0], 1.25);
    cmp("neck1", p0.neck[1], 1.25);
    cmp("neck2", p0.neck[2], 1.25);
    cmp("dec_masks", p0.dec_masks, 1.25);
    cmp("dec_iou", p0.dec_iou, 1.5);
    cmp("dec_obj", p0.dec_obj, 1.5);
    cmp("ptr0", p0.ptr, 1.5);
    cmp("mem0", p0.mem, 1.5);
    if (T > 1) { cmp("memattn1", probes[1].memattn, 1.5); }
    std::vector<float> masks, scores;
    for (const auto& p : probes) {
      masks.insert(masks.end(), p.masks.begin(), p.masks.end());
      scores.insert(scores.end(), p.scores.begin(), p.scores.end());
    }
    // Tight on purpose: a memory's temporal embedding one row off reads
    // 1.11x / 0.70x here (correct: 0.12x / 0.04x on the M4 Pro).
    cmp("masks", masks, 0.6);
    cmp("scores", scores, 0.6);
    // The public path from the u8 frames, measured against its booking:
    // the detector's scratch, the tracker's, the memories held.
    {
      Npy fr;
      ASSERT_TRUE(read_npy_(c / "frames.npy", &fr));
      const int H = fr.shape[2], W = fr.shape[3];
      std::vector<std::pair<int, MetalSam3::ObjectPrompt>> op;
      for (const auto& [id, rp] : prompts) {
        MetalSam3::ObjectPrompt o;
        for (std::size_t j = 0; j < rp.size(); ++j) {
          const float x = rp[j][0] * W / 1008.0f, y = rp[j][1] * H / 1008.0f;
          const int lab = (int)rp[j][2];
          if (lab == 2) {
            o.has_box = true;
            o.box.x1 = x;
            o.box.y1 = y;
          } else if (lab == 3) {
            o.box.x2 = x;
            o.box.y2 = y;
          } else {
            o.points.push_back({x, y, lab == 1});
          }
        }
        op.emplace_back(id, std::move(o));
      }
      m->release_scratch();
      auto tr2 = MetalSam3::track_begin(T);
      std::vector<std::vector<MetalSam3::Tracked>> res((std::size_t)T);
      bool ok = true;
      std::vector<std::uint8_t> planar((std::size_t)3 * H * W);
      const std::size_t grown = device_peak_of_(mc, [&] {
        for (int f = 0; f < T && ok; ++f) {
          for (std::size_t k = 0; k < planar.size(); ++k) {
            planar[k] = fr.raw[(std::size_t)f * planar.size() + k];
          }
          std::vector<float> planes;
          ok = m->track(*tr2, planar.data(), W, H, (std::size_t)W,
                        f == 0 ? op
                               : std::vector<std::pair<
                                     int, MetalSam3::ObjectPrompt>>{},
                        &res[(std::size_t)f], &planes, &err);
        }
      });
      ASSERT_TRUE(ok);
      if (!ok) { std::printf("  %s\n", err.c_str()); }
      const std::uint64_t booked =
          MetalSam3::scratch_bytes(cfg, 1, H, W) +
          MetalSam3::track_scratch_bytes(n, H, W) +
          (std::uint64_t)n * MetalSam3::track_object_bytes();
      std::printf("    from u8: grew %.1f MB, booked %.1f MB (memories "
                  "%.1f of %.1f)\n",
                  grown / 1048576.0, booked / 1048576.0,
                  tr2->bytes() / 1048576.0,
                  n * MetalSam3::track_object_bytes() / 1048576.0);
      EXPECT_TRUE(grown <= booked);
      EXPECT_TRUE(m->scratch_held() ==
                  MetalSam3::scratch_bytes(cfg, 1, H, W) +
                      MetalSam3::track_scratch_bytes(n, H, W));
      // The scores follow the processor's pixel values.
      std::vector<float> sc;
      for (const auto& r : res) {
        for (const auto& o : r) { sc.push_back(o.score); }
      }
      Npy rs;
      ASSERT_TRUE(read_npy_(c / "f32" / "scores.npy", &rs));
      std::printf("    from u8: scores %.5f from the reference\n",
                  rel_l2_(sc, rs.floats()));
      EXPECT_TRUE(rel_l2_(sc, rs.floats()) < 0.01);
    }
    // Each frame's masks agree where the reference's are decided.
    Npy rm;
    ASSERT_TRUE(read_npy_(c / "f32" / "masks.npy", &rm));
    const std::vector<float> ref = rm.floats();
    for (int f = 0; f < T; ++f) {
      for (int i = 0; i < n; ++i) {
        const std::size_t o = ((std::size_t)f * n + i) * 288 * 288;
        long inter = 0, uni = 0;
        for (std::size_t px = 0; px < 288u * 288u; ++px) {
          const bool a = masks[o + px] > 0.0f, b = ref[o + px] > 0.0f;
          inter += a && b;
          uni += a || b;
        }
        const double iou = uni > 0 ? (double)inter / uni : 1.0;
        if (iou < 0.97) {
          std::printf("    frame %d object %d: IoU %.4f\n", f, i + 1, iou);
        }
        EXPECT_TRUE(iou >= 0.95);
      }
    }
  }
}

namespace {

// A clip's frames, one a beat, each with its own sideband.
class ClipSource : public TypedStage<ClipSource> {
public:
  static constexpr const char* kTypeName = "ut-sam3-clip-src";
  using TypedStage::TypedStage;
  std::vector<std::vector<std::uint8_t>> frames;
  std::vector<FlexData> sidebands;
  int h = 0, w = 0, next = 0;

  void reset_run_state() override { next = 0; }

  Job
  process(RuntimeContext& ctx) override
  {
    if (next >= (int)frames.size()) {
      ctx.signal_done();
      co_return;
    }
    auto b = std::make_unique<TensorBeatPayload>();
    b->dtype = TensorBeat::DType::U8;
    b->shape = {3, h, w};
    const auto& px = frames[(std::size_t)next];
    b->resize_contiguous(px.size());
    std::memcpy(b->as_u8(), px.data(), px.size());
    b->sideband = (std::size_t)next < sidebands.size()
                      ? sidebands[(std::size_t)next]
                      : FlexData::make_object();
    ++next;
    co_await ctx.write(0, std::move(b));
  }

  const StageSpec&
  spec() const noexcept override
  {
    static const PortSpec op[] = {{.name = "out", .doc = "", .type = nullptr}};
    static const StageSpec s = {.type_name = kTypeName, .doc = "",
                                .display_name = "", .oports = op};
    return s;
  }
};

}  // namespace

// The release's Sam3VideoModel tracking what a text prompt names, frame by
// frame in streaming mode, against tools/dump_sam3_video_golden.py.
TEST(sam3, the_text_tracker_matches_the_reference)
{
  const char* g = env_("VPIPE_SAM3_VIDEO_GOLDEN");
  const char* mp = env_("VPIPE_SAM3_TEST_MODEL_PATH");
  if (g == nullptr || mp == nullptr) {
    std::printf("  SKIP: VPIPE_SAM3_VIDEO_GOLDEN / _TEST_MODEL_PATH "
                "unset\n");
    return;
  }
  const fs::path c(g);
  std::string prompt;
  int H = 0, W = 0;
  {
    std::ifstream f(c / "meta.json");
    std::stringstream ss;
    ss << f.rdbuf();
    const FlexData js = FlexData::from_json(ss.str());
    prompt = js.as_object().at("prompt").as_string();
    H = (int)js.as_object().at("height").as_real();
    W = (int)js.as_object().at("width").as_real();
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  ASSERT_TRUE(mc != nullptr);
  if (mc == nullptr) { return; }
  MetalSam3::Config cfg;
  std::string err;
  ASSERT_TRUE(MetalSam3::resolve(mp, &cfg, &err));
  cfg.tracker = true;
  // The steel attention on every GPU: on the matrix cores' one a query of
  // the golden's first frame scores 0.5001 against the 0.5 line (the
  // reference keeps it under), one more object, and every later id shifts
  // -- a tie, not the orchestration. Steel there: 20 of 20 frames, M6.
  const bool had = std::getenv("VPIPE_SAM3_NO_NAX_ATTN") != nullptr;
  if (!had) { setenv("VPIPE_SAM3_NO_NAX_ATTN", "1", 1); }
  auto m = MetalSam3::load(genai::WeightSet::open(mp, nullptr), mc, cfg,
                           &err);
  if (!had) { unsetenv("VPIPE_SAM3_NO_NAX_ATTN"); }
  ASSERT_TRUE(m != nullptr);
  if (!m) {
    std::printf("  %s\n", err.c_str());
    return;
  }
  Npy pv;
  ASSERT_TRUE(read_npy_(c / "pixel_values.npy", &pv));
  const std::vector<float> pvf = pv.floats();
  const int T = (int)(pvf.size() / (3u * 1008u * 1008u));
  auto tr = MetalSam3::track_begin(0);
  auto clampv = [](float v) { return std::clamp(v, -20.0f, 20.0f); };
  auto rel = [&](const float* a, const float* b, std::size_t n) {
    double num = 0, den = 0;
    for (std::size_t i = 0; i < n; ++i) {
      const double d = clampv(a[i]) - clampv(b[i]);
      num += d * d;
      den += (double)clampv(b[i]) * clampv(b[i]);
    }
    return std::sqrt(num / std::max(den, 1e-12));
  };
  int id_frames = 0, worst_iou_frame = -1, frames_over = 0;
  double worst_iou = 1.0, ref_iou = 1.0;
  std::vector<double> ratios;
  for (int f = 0; f < T; ++f) {
    std::vector<MetalSam3::Tracked> res;
    std::vector<float> masks;
    MetalSam3::TextProbe tp;
    const bool ok = m->track_text_probe(
        *tr, pvf.data() + (std::size_t)f * 3 * 1008 * 1008, W, H, prompt,
        64, &res, &masks, &tp, &err);
    ASSERT_TRUE(ok);
    if (!ok) {
      std::printf("  %s\n", err.c_str());
      return;
    }
    const fs::path fd = c / "f32" / fmt("frame_{:03d}", f)();
    const fs::path bd = c / "bf16" / fmt("frame_{:03d}", f)();
    if (f == 0) {
      std::vector<float> ds = tp.det_scores;
      std::sort(ds.begin(), ds.end());
      std::printf("  frame 0's detections:");
      for (float d : ds) { std::printf(" %.4f", d); }
      std::printf("\n");
    }
    Npy ids, lr_ids, lowres, gm, blr_ids, blowres;
    ASSERT_TRUE(read_npy_(fd / "ids.npy", &ids));
    ASSERT_TRUE(read_npy_(fd / "lr_ids.npy", &lr_ids));
    ASSERT_TRUE(read_npy_(fd / "lowres.npy", &lowres));
    ASSERT_TRUE(read_npy_(fd / "masks.npy", &gm));
    const bool have_b = read_npy_(bd / "lr_ids.npy", &blr_ids) &&
                        read_npy_(bd / "lowres.npy", &blowres);
    std::vector<int> want, got;
    for (std::size_t i = 0; i < ids.n; ++i) { want.push_back((int)ids.f(i)); }
    for (const auto& r : res) { got.push_back(r.id); }
    id_frames += want == got;
    const std::size_t P = 288 * 288, pl = (std::size_t)H * W;
    const std::vector<float> lr = lowres.floats();
    const std::vector<float> blr = have_b ? blowres.floats()
                                          : std::vector<float>{};
    double me = 0, mb = 0;
    int nb = 0;
    for (std::size_t k = 0; k < tp.lr_ids.size(); ++k) {
      for (std::size_t j = 0; j < lr_ids.n; ++j) {
        if ((int)lr_ids.f(j) != tp.lr_ids[k]) { continue; }
        const double e = rel(&tp.lowres[k * P], &lr[j * P], P);
        me = std::max(me, e);
        for (std::size_t q = 0; have_b && q < blr_ids.n; ++q) {
          if ((int)blr_ids.f(q) != tp.lr_ids[k]) { continue; }
          const double b = rel(&blr[q * P], &lr[j * P], P);
          mb = std::max(mb, b);
          if (b > 1e-3) { ratios.push_back(e / b); }
          ++nb;
        }
      }
    }
    // Each frame's worst object within twice the reference's own.
    frames_over += me > std::max(2.0 * mb, 0.02);
    // Binary masks at the picture's size, per id.
    double fi = 1.0;
    for (std::size_t r = 0; r < res.size(); ++r) {
      for (std::size_t j = 0; j < ids.n; ++j) {
        if ((int)ids.f(j) != res[r].id) { continue; }
        long in = 0, un = 0;
        for (std::size_t q = 0; q < pl; ++q) {
          const bool a = masks[r * pl + q] > 0.5f;
          const bool b = gm.raw[j * pl + q] != 0;
          in += a && b;
          un += a || b;
        }
        if (un > 0) { fi = std::min(fi, (double)in / (double)un); }
      }
    }
    if (fi < worst_iou) {
      worst_iou = fi;
      worst_iou_frame = f;
    }
    // The reference's own bf16 masks against its fp32, the same way.
    Npy bids, bm;
    if (read_npy_(bd / "ids.npy", &bids) && read_npy_(bd / "masks.npy", &bm)) {
      for (std::size_t r = 0; r < bids.n; ++r) {
        for (std::size_t j = 0; j < ids.n; ++j) {
          if (ids.f(j) != bids.f(r)) { continue; }
          long in = 0, un = 0;
          for (std::size_t q = 0; q < pl; ++q) {
            const bool a = bm.raw[r * pl + q] != 0;
            const bool b = gm.raw[j * pl + q] != 0;
            in += a && b;
            un += a || b;
          }
          if (un > 0) {
            ref_iou = std::min(ref_iou, (double)in / (double)un);
          }
        }
      }
    }
    std::printf("  frame %2d: %2zu objects (ref %2zu), dets %zu, lowres "
                "worst %.4f (ref bf16 %.4f, %d), mask IoU worst %.3f\n",
                f, got.size(), want.size(), tp.det_scores.size(), me, mb,
                nb, fi);
  }
  std::sort(ratios.begin(), ratios.end());
  const double med = ratios.empty() ? 0 : ratios[ratios.size() / 2];
  std::printf("  ids as the reference's on %d of %d frames; lowres x ref "
              "bf16 median %.2f, %d frame(s) over twice its worst; worst "
              "mask IoU %.3f (frame %d), the reference's bf16 %.3f\n",
              id_frames, T, med, frames_over, worst_iou, worst_iou_frame,
              ref_iou);
  ASSERT_TRUE(id_frames == T);
  ASSERT_TRUE(med < 0.7);
  ASSERT_TRUE(frames_over == 0);
  ASSERT_TRUE(worst_iou >= std::min(0.85, ref_iou));
}

// The segment stage tracking the tracker golden's clip: the objects in the
// config, or in the first beat's sideband; the masks those of the family's
// runner driven directly, the plan's arena what a frame holds.
TEST(sam3, the_segment_stage_tracks_objects)
{
  const auto cs = tracker_cases_();
  const char* mp = env_("VPIPE_SAM3_TEST_MODEL_PATH");
  if (cs.empty() || mp == nullptr) {
    std::printf("  SKIP: VPIPE_SAM3_TRACKER_GOLDEN / _TEST_MODEL_PATH "
                "unset\n");
    return;
  }
  const fs::path c = cs[0];
  Npy fr;
  ASSERT_TRUE(read_npy_(c / "frames.npy", &fr));
  const int T = fr.shape[0], h = fr.shape[2], w = fr.shape[3];
  const std::size_t fsz = (std::size_t)3 * h * w, hw = (std::size_t)h * w;
  std::vector<std::vector<std::uint8_t>> frames((std::size_t)T);
  for (int f = 0; f < T; ++f) {
    frames[(std::size_t)f].assign(fr.raw.begin() + (std::ptrdiff_t)(f * fsz),
                                  fr.raw.begin() +
                                      (std::ptrdiff_t)((f + 1) * fsz));
  }
  // The golden's prompts in the picture's pixels, as stage JSON.
  FlexData objs = FlexData::make_array();
  std::vector<segment::ObjectPrompt> ops;
  for (const auto& [id, rp] : tracker_prompts_(c)) {
    segment::ObjectPrompt o;
    o.id = id;
    FlexData e = FlexData::make_object();
    FlexData pts = FlexData::make_array();
    FlexData box = FlexData::make_array();
    for (const auto& p : rp) {
      const float x = p[0] * w / 1008.0f, y = p[1] * h / 1008.0f;
      const int lab = (int)p[2];
      if (lab >= 2) {
        box.as_array().push_back(FlexData::make_real(x));
        box.as_array().push_back(FlexData::make_real(y));
        (lab == 2 ? o.box.x1 : o.box.x2) = x;
        (lab == 2 ? o.box.y1 : o.box.y2) = y;
        o.has_box = true;
      } else {
        FlexData q = FlexData::make_array();
        q.as_array().push_back(FlexData::make_real(x));
        q.as_array().push_back(FlexData::make_real(y));
        q.as_array().push_back(FlexData::make_int(lab));
        pts.as_array().push_back(std::move(q));
        o.points.push_back({x, y, lab == 1});
      }
    }
    e.as_object().insert("id", FlexData::make_int(id));
    if (!pts.as_array().empty()) {
      e.as_object().insert("points", std::move(pts));
    }
    if (!box.as_array().empty()) {
      e.as_object().insert("box", std::move(box));
    }
    objs.as_array().push_back(std::move(e));
    ops.push_back(std::move(o));
  }
  const int n = (int)ops.size();
  // The runner, driven directly.
  std::vector<std::vector<float>> want((std::size_t)T);
  segment::Accel acc;
  acc.tracker = true;
  {
    Session ls;
    std::string err;
    auto r = segment::sam3_family().load(&ls, mp, acc, &err);
    ASSERT_TRUE(r != nullptr);
    if (!r) {
      std::printf("  %s\n", err.c_str());
      return;
    }
    for (int f = 0; f < T; ++f) {
      segment::Query q;
      q.track = segment::Track::kVideo;
      if (f == 0) { q.objects = ops; }
      segment::Result res;
      ASSERT_TRUE(r->segment(frames[(std::size_t)f].data(), w, h,
                             (std::size_t)w, q, &res, &err));
      ASSERT_TRUE(res.masks == n);
      want[(std::size_t)f] = res.planes;
    }
  }
  segment::Plan plan;
  std::string perr;
  segment::Query pq;
  pq.track = segment::Track::kVideo;
  ASSERT_TRUE(segment::sam3_family().plan(mp, acc, pq, &plan, &perr));
  std::uint64_t held = 0;
  for (const auto& [f, b] : plan.weights) { held += b; }
  for (int arm = 0; arm < 2; ++arm) {
    // 0: the objects in the config; 1: in the first beat's sideband.
    Session sess;
    MetalCompute* mc = sess.metal_compute();
    auto* mgr = sess.services()->generative_model_manager();
    auto pl = std::make_unique<Pipeline>("p", &sess);
    auto src_u = std::make_unique<ClipSource>(&sess, "src",
                                              std::vector<InEdge>{},
                                              FlexData::make_object());
    src_u->frames = frames;
    src_u->h = h;
    src_u->w = w;
    if (arm == 1) {
      FlexData sb = FlexData::make_object();
      sb.as_object().insert("objects", objs);
      src_u->sidebands = {sb};
    }
    src_u->allocate_oports(1);
    auto* src = pl->insert_stage(std::move(src_u));
    FlexData cfg = FlexData::make_object();
    bag::set_text(cfg, "hf_dir", mp);
    bag::set_text(cfg, "output", "probability");
    if (arm == 0) {
      cfg.as_object().insert("objects", objs);
    } else {
      bag::set_text(cfg, "track", "video");
    }
    auto* st = static_cast<SegmentStage*>(pl->insert_stage(
        std::make_unique<SegmentStage>(&sess, "seg",
                                       std::vector<InEdge>{{src, 0}},
                                       cfg)));
    Sam3Sink* sinks[5];
    for (unsigned o = 0; o < 5; ++o) {
      sinks[o] = static_cast<Sam3Sink*>(pl->insert_stage(
          std::make_unique<Sam3Sink>(&sess, fmt("sink{}", o)(),
                                     std::vector<InEdge>{{st, o}},
                                     FlexData::make_object())));
    }
    bool ok = false;
    const std::size_t grown = device_peak_of_(mc, [&] {
      PipelineRuntime rt(pl.get(), &sess);
      ok = rt.launch();
      if (ok) {
        rt.wait_idle();
        rt.stop();
      }
    });
    ASSERT_TRUE(ok);
    std::size_t off = 0;
    for (std::size_t k = 0; k < sinks[0]->data.size(); ++k) {
      const auto& s = sinks[0]->shapes[k];
      const std::vector<float>& wp = want[std::min(k, want.size() - 1)];
      const bool same =
          s.size() == 3 && s[0] == n && s[1] == h && s[2] == w &&
          sinks[0]->data[k].size() == wp.size() * 4 &&
          std::memcmp(sinks[0]->data[k].data(), wp.data(),
                      wp.size() * 4) == 0;
      off += !same;
    }
    std::size_t ids_off = 0;
    for (const FlexData& rec : sinks[4]->records) {
      const FlexData segs = rec.as_object().at("segments");
      bool good = segs.is_array() && (int)segs.as_array().size() == n;
      for (int i = 0; good && i < n; ++i) {
        good = bag::integer(segs.as_array().at((std::size_t)i), "id", -1) ==
               ops[(std::size_t)i].id;
      }
      ids_off += !good;
    }
    (void)hw;
    const std::uint64_t run = st->run_bytes(h, w);
    const std::size_t after = mgr->declared_scratch("segment:seg");
    std::printf("  tracking (%s): %zu frames, %zu off the runner, %zu "
                "records off; arena %.1f MB (the picture's %.1f), %.1f "
                "after; device grew %.1f MB of %.1f booked (weights "
                "%.1f)\n",
                arm == 0 ? "config objects" : "sideband objects",
                sinks[0]->data.size(), off, ids_off,
                sinks[0]->booked / 1048576.0, run / 1048576.0,
                after / 1048576.0, grown / 1048576.0,
                (held + run) / 1048576.0, held / 1048576.0);
    EXPECT_TRUE((int)sinks[0]->data.size() == T);
    EXPECT_TRUE(off == 0 && ids_off == 0);
    EXPECT_TRUE(sinks[0]->booked == run && run > 0);
    EXPECT_TRUE(after == 0);
    EXPECT_TRUE(grown <= held + run);
  }
}

// The segment stage tracking a video by its prompt (the text golden's
// first frames): the prompt in the config, or in the first beat's
// sideband; the masks and ids those of the runner driven directly.
TEST(sam3, the_segment_stage_tracks_a_prompt)
{
  const char* g = env_("VPIPE_SAM3_VIDEO_GOLDEN");
  const char* mp = env_("VPIPE_SAM3_TEST_MODEL_PATH");
  if (g == nullptr || mp == nullptr) {
    std::printf("  SKIP: VPIPE_SAM3_VIDEO_GOLDEN / _TEST_MODEL_PATH "
                "unset\n");
    return;
  }
  const fs::path c(g);
  std::string prompt;
  {
    std::ifstream f(c / "meta.json");
    std::stringstream ss;
    ss << f.rdbuf();
    prompt = FlexData::from_json(ss.str()).as_object().at("prompt")
                 .as_string();
  }
  Npy fr;
  ASSERT_TRUE(read_npy_(c / "frames.npy", &fr));
  const int T = std::min(fr.shape[0], 10), h = fr.shape[2], w = fr.shape[3];
  const std::size_t fsz = (std::size_t)3 * h * w;
  std::vector<std::vector<std::uint8_t>> frames((std::size_t)T);
  for (int f = 0; f < T; ++f) {
    frames[(std::size_t)f].assign(fr.raw.begin() + (std::ptrdiff_t)(f * fsz),
                                  fr.raw.begin() +
                                      (std::ptrdiff_t)((f + 1) * fsz));
  }
  const int cap = 32;
  segment::Accel acc;
  acc.tracker = true;
  segment::Query rq;
  rq.track = segment::Track::kVideo;
  rq.text_track = true;
  rq.prompt = prompt;
  rq.max_instances = cap;
  std::vector<std::vector<float>> want((std::size_t)T);
  std::vector<std::vector<int>> want_ids((std::size_t)T);
  {
    Session ls;
    std::string err;
    auto r = segment::sam3_family().load(&ls, mp, acc, &err);
    ASSERT_TRUE(r != nullptr);
    if (!r) {
      std::printf("  %s\n", err.c_str());
      return;
    }
    for (int f = 0; f < T; ++f) {
      segment::Result res;
      ASSERT_TRUE(r->segment(frames[(std::size_t)f].data(), w, h,
                             (std::size_t)w, rq, &res, &err));
      want[(std::size_t)f] = res.planes;
      for (const auto& sg : res.segments) {
        want_ids[(std::size_t)f].push_back(sg.id);
      }
    }
  }
  ASSERT_TRUE(!want_ids[0].empty());
  segment::Plan plan;
  std::string perr;
  ASSERT_TRUE(segment::sam3_family().plan(mp, acc, rq, &plan, &perr));
  std::uint64_t held = 0;
  for (const auto& [f, b] : plan.weights) { held += b; }
  for (int arm = 0; arm < 2; ++arm) {
    // 0: the prompt in the config; 1: in the first beat's sideband.
    Session sess;
    MetalCompute* mc = sess.metal_compute();
    auto* mgr = sess.services()->generative_model_manager();
    auto pl = std::make_unique<Pipeline>("p", &sess);
    auto src_u = std::make_unique<ClipSource>(&sess, "src",
                                              std::vector<InEdge>{},
                                              FlexData::make_object());
    src_u->frames = frames;
    src_u->h = h;
    src_u->w = w;
    if (arm == 1) {
      FlexData sb = FlexData::make_object();
      bag::set_text(sb, "prompt", prompt);
      src_u->sidebands = {sb};
    }
    src_u->allocate_oports(1);
    auto* src = pl->insert_stage(std::move(src_u));
    FlexData cfg = FlexData::make_object();
    bag::set_text(cfg, "hf_dir", mp);
    bag::set_text(cfg, "output", "probability");
    bag::set_text(cfg, "track", "video");
    cfg.as_object().insert("max_instances", FlexData::make_int(cap));
    if (arm == 0) { bag::set_text(cfg, "prompt", prompt); }
    auto* st = static_cast<SegmentStage*>(pl->insert_stage(
        std::make_unique<SegmentStage>(&sess, "seg",
                                       std::vector<InEdge>{{src, 0}},
                                       cfg)));
    Sam3Sink* sinks[5];
    for (unsigned o = 0; o < 5; ++o) {
      sinks[o] = static_cast<Sam3Sink*>(pl->insert_stage(
          std::make_unique<Sam3Sink>(&sess, fmt("sink{}", o)(),
                                     std::vector<InEdge>{{st, o}},
                                     FlexData::make_object())));
    }
    bool ok = false;
    const std::size_t grown = device_peak_of_(mc, [&] {
      PipelineRuntime rt(pl.get(), &sess);
      ok = rt.launch();
      if (ok) {
        rt.wait_idle();
        rt.stop();
      }
    });
    ASSERT_TRUE(ok);
    std::size_t off = 0, ids_off = 0;
    for (std::size_t k = 0; k < sinks[0]->data.size() && k < want.size();
         ++k) {
      const std::vector<float>& wp = want[k];
      const bool same = sinks[0]->data[k].size() == wp.size() * 4 &&
                        std::memcmp(sinks[0]->data[k].data(), wp.data(),
                                    wp.size() * 4) == 0;
      off += !same;
    }
    for (std::size_t k = 0; k < sinks[4]->records.size() && k < want.size();
         ++k) {
      const FlexData segs = sinks[4]->records[k].as_object().at("segments");
      bool good = segs.is_array() &&
                  segs.as_array().size() == want_ids[k].size();
      for (std::size_t i = 0; good && i < want_ids[k].size(); ++i) {
        const FlexData sg = segs.as_array().at(i);
        good = bag::integer(sg, "id", -1) == want_ids[k][i] &&
               bag::text(sg, "label") == prompt;
      }
      ids_off += !good;
    }
    const std::uint64_t run = st->run_bytes(h, w);
    const std::size_t after = mgr->declared_scratch("segment:seg");
    std::printf("  tracking '%s' (%s): %zu frames, %zu objects at the "
                "last, %zu off the runner, %zu records off; arena %.1f MB "
                "(the picture's %.1f), %.1f after; device grew %.1f MB of "
                "%.1f booked (weights %.1f)\n",
                prompt.c_str(), arm == 0 ? "config" : "sideband",
                sinks[0]->data.size(), want_ids.back().size(), off, ids_off,
                sinks[0]->booked / 1048576.0, run / 1048576.0,
                after / 1048576.0, grown / 1048576.0,
                (held + run) / 1048576.0, held / 1048576.0);
    EXPECT_TRUE((int)sinks[0]->data.size() == T);
    EXPECT_TRUE((int)sinks[4]->records.size() == T);
    EXPECT_TRUE(off == 0 && ids_off == 0);
    EXPECT_TRUE(sinks[0]->booked == run && run > 0);
    EXPECT_TRUE(after == 0);
    EXPECT_TRUE(grown <= held + run);
  }
}
