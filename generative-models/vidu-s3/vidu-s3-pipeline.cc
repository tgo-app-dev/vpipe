#include "generative-models/vidu-s3/vidu-s3-pipeline.h"

#include "common/vpipe-format.h"
#include "generative-models/shared/torch-randn.h"
#include "generative-models/vidu-s3/metal-vidu-s3-refiner.h"
#include "generative-models/vidu-s3/metal-vidu-s3-vae.h"

#include <CommonCrypto/CommonDigest.h>

#include <algorithm>
#include <chrono>
#include <cstring>

namespace vpipe {
namespace genai {
namespace vidu_s3 {

namespace {

constexpr int kAudioHead = 8;     // the picture's audio tokens
constexpr int kAudioChunk = 25;   // a half second's
constexpr int kAvatarFrames = 3;  // latent frames a chunk

// torch's CPU normal stream drawn [frames * h * w, C], laid out [C,
// frames, h, w] (the release's reshape and permute).
std::vector<float>
chunk_noise_(TorchCpuRandn& gen, int frames, int h, int w, int C)
{
  const std::size_t hw = (std::size_t)h * w;
  const std::size_t n = (std::size_t)frames * hw;
  const std::vector<float> raw = gen.randn(n * (std::size_t)C);
  std::vector<float> out(raw.size());
  for (std::size_t t = 0; t < n; ++t) {
    for (int c = 0; c < C; ++c) {
      out[(std::size_t)c * n + t] = raw[t * (std::size_t)C + c];
    }
  }
  return out;
}

// x to the nearest bfloat16 (even on a tie), back as f32.
float
bf16_(float x)
{
  std::uint32_t u;
  std::memcpy(&u, &x, 4);
  if ((u & 0x7f800000u) != 0x7f800000u) {
    u += 0x7fffu + ((u >> 16) & 1u);
  }
  u &= 0xffff0000u;
  std::memcpy(&x, &u, 4);
  return x;
}

// Columns [a, b) of a [rows, cols] matrix.
std::vector<float>
cols_(const float* m, int rows, int cols, int a, int b)
{
  std::vector<float> s((std::size_t)rows * (b - a));
  for (int r = 0; r < rows; ++r) {
    std::memcpy(s.data() + (std::size_t)r * (b - a),
                m + (std::size_t)r * cols + a, (std::size_t)(b - a) * 4);
  }
  return s;
}

// The frames [f0, f0 + n) of a [C, T, hw] latent.
std::vector<float>
frames_(const float* z, int C, int T, std::size_t hw, int f0, int n)
{
  std::vector<float> s((std::size_t)C * n * hw);
  for (int c = 0; c < C; ++c) {
    std::memcpy(s.data() + (std::size_t)c * n * hw,
                z + ((std::size_t)c * T + f0) * hw, (std::size_t)n * hw * 4);
  }
  return s;
}

// [C, Ta, hw] and [C, Tb, hw] -> [C, Ta + Tb, hw].
std::vector<float>
cat_(const std::vector<float>& a, int Ta, const std::vector<float>& b,
     int Tb, int C, std::size_t hw)
{
  std::vector<float> s((std::size_t)C * (Ta + Tb) * hw);
  for (int c = 0; c < C; ++c) {
    float* d = s.data() + (std::size_t)c * (Ta + Tb) * hw;
    std::memcpy(d, a.data() + (std::size_t)c * Ta * hw,
                (std::size_t)Ta * hw * 4);
    std::memcpy(d + (std::size_t)Ta * hw, b.data() + (std::size_t)c * Tb * hw,
                (std::size_t)Tb * hw * 4);
  }
  return s;
}

}  // namespace

int
backbone_chunks(const Config& cfg, const BackboneRequest& rq)
{
  if (cfg.avatar()) {
    if (rq.audio_tokens < kAudioHead) { return 0; }
    return 1 + (rq.audio_tokens - kAudioHead) / kAudioChunk;
  }
  return rq.source_frames;
}

bool
PreviewPacer::due(int done, int total, int pixel_frames, double now)
{
  bool ok = done >= total;
  if (!ok) {
    // The run's forwards cut into `limit` equal spans, one preview a
    // span at most (the last forward's the last span's): never more than
    // `limit`, and as many as the cap allows where forwards are many.
    auto span = [&](int d) {
      return limit > 0 ? (long long)d * limit / std::max(total, 1)
                       : (long long)d;
    };
    ok = span(done) > span(_last_done) &&
         (!playback || _shown == 0 || fps <= 0.0 ||
          now - _last_at >= _last_frames / fps);
  }
  if (ok) {
    _last_done = done;
    _last_frames = pixel_frames;
    _last_at = now;
    ++_shown;
  }
  return ok;
}

int
backbone_forwards(const MetalViduS3Backbone& m, const BackboneRequest& rq)
{
  const Config& cfg = m.config();
  const int S = (int)m.options().times.size();
  const int n = backbone_chunks(cfg, rq);
  if (n <= 0) { return 0; }
  if (!cfg.avatar()) { return n * (S - 1); }
  // The head, then each chunk's evaluations, and the clean commit of the
  // chunks still inside the sink.
  const int clean = std::max(0, (m.options().sink - 1) / kAvatarFrames);
  return 1 + (n - 1) * (S - 1) + std::min(clean, n - 1);
}

bool
run_backbone(MetalViduS3Backbone& m, const BackboneRequest& rq,
             std::vector<std::vector<float>>* chunks,
             std::vector<int>* frames, std::string* err)
{
  auto fail = [&](const std::string& s) {
    if (err != nullptr) { *err = s; }
    return false;
  };
  if (err != nullptr) { err->clear(); }
  const Config& cfg = m.config();
  const bool avatar = cfg.avatar();
  // Mini Avatar's loop is in bf16 where Pro's is in f32: its noise drawn
  // f32 and rounded, its velocity a bf16 tensor so `velocity * (s - t)`
  // a bf16 product, the chunk rounded after its evaluations
  // (dense_backbone.infer). Mini Editing's velocity is `.float()`: f32.
  const bool bf16_loop = avatar && cfg.mini();
  const int C = cfg.video_ch, h = rq.h, w = rq.w;
  const std::size_t hw = (std::size_t)h * w;
  const std::vector<float>& T = m.options().times;
  const int S = (int)T.size();
  if (h <= 0 || w <= 0 || S < 2 || T.front() != 0.0f) {
    return fail("vidu-s3: a schedule from 1 down to 0 and a latent grid");
  }
  if ((rq.caption == nullptr || rq.caption_tokens <= 0) &&
      rq.captions.empty()) {
    return fail("vidu-s3: no caption");
  }
  if (!avatar && (!rq.captions.empty() || !rq.ref_changes.empty())) {
    return fail("vidu-s3: editing takes one caption and its references");
  }
  for (const auto& seg : rq.captions) {
    if (seg.rows == nullptr || seg.tokens <= 0) {
      return fail("vidu-s3: a timeline segment without its caption");
    }
  }
  const int n = backbone_chunks(cfg, rq);
  if (n <= 0 || (avatar && n < 2)) {
    return fail(avatar ? "vidu-s3: the audio is shorter than half a second"
                       : "vidu-s3: no source frames");
  }
  if (avatar && rq.head == nullptr) {
    return fail("vidu-s3: an avatar request takes its picture's latent");
  }
  if (!avatar && rq.source == nullptr) {
    return fail("vidu-s3: an editing request takes its source's latent");
  }
  const int AC = cfg.dac_ch + cfg.speech_ch;
  const int total = backbone_forwards(m, rq);
  int done = 0;
  auto progress = [&]() {
    ++done;
    return !rq.progress || rq.progress(done, total);
  };
  chunks->clear();
  frames->clear();
  TorchCpuRandn gen(rq.seed);
  // The scratch at the run's widest: its longest caption, its widest
  // reference set.
  {
    MetalViduS3Backbone::RunShape sh;
    sh.grid_h = h;
    sh.grid_w = w;
    sh.caption_tokens = rq.caption_tokens;
    for (const auto& seg : rq.captions) {
      sh.caption_tokens = std::max(sh.caption_tokens, seg.tokens);
    }
    auto tokens = [](const std::vector<MetalViduS3Backbone::Input::Ref>& v) {
      int t = 0;
      for (const auto& r : v) { t += r.grid.tokens(); }
      return t;
    };
    sh.ref_tokens = std::max(tokens(rq.refs), avatar ? 0 : (int)hw);
    for (const auto& ch : rq.ref_changes) {
      sh.ref_tokens = std::max(sh.ref_tokens, tokens(ch.refs));
    }
    m.reserve_scratch(sh);
  }
  auto run = m.begin();
  std::vector<MetalViduS3Backbone::Input::Ref> refs = rq.refs;
  // Editing's references default to the source's first frame.
  std::vector<float> src0;
  if (!avatar && refs.empty()) {
    src0 = frames_(rq.source, C, rq.source_frames, hw, 0, 1);
    MetalViduS3Backbone::Input::Ref r;
    r.lat = src0.data();
    r.grid = {1, h, w};
    refs.push_back(r);
  }
  // Avatar's timelines: chunk c's caption and references.
  int cap_at = -1;
  std::size_t ref_next = 0;
  const float* caption = rq.caption;
  int caption_tokens = rq.caption_tokens;
  auto forward = [&](const float* video, int nf, int step,
                     const std::vector<float>* audio, int atok,
                     const float* source, bool commit,
                     std::vector<float>* vel) {
    MetalViduS3Backbone::Input in;
    in.video = video;
    in.grid = {nf, h, w};
    in.step = step;
    in.audio = audio != nullptr ? audio->data() : nullptr;
    in.audio_tokens = atok;
    in.caption = caption;
    in.caption_tokens = caption_tokens;
    in.refs = refs;
    in.source = source;
    in.commit = commit;
    return m.forward(*run, in, vel, err);
  };
  // The clip so far for a preview: the committed chunks, then `video`'s
  // clean estimate at the step just taken to `nt` (x_nt - nt v), laid
  // out [C, frames, h, w].
  auto preview = [&](const std::vector<float>& video, int nf,
                     const std::vector<float>& v, float nt) {
    if (!rq.preview) { return; }
    int tf = nf;
    for (const int f : *frames) { tf += f; }
    if (rq.preview_due && !rq.preview_due(done, total, tf)) { return; }
    std::vector<float> lat((std::size_t)C * tf * hw);
    int at = 0;
    auto lay = [&](const float* src, int f, const float* vel, float k) {
      for (int c = 0; c < C; ++c) {
        const float* s = src + (std::size_t)c * f * hw;
        float* d = lat.data() + ((std::size_t)c * tf + at) * hw;
        const std::size_t n = (std::size_t)f * hw;
        if (vel == nullptr) {
          std::copy(s, s + n, d);
        } else {
          const float* q = vel + (std::size_t)c * f * hw;
          for (std::size_t j = 0; j < n; ++j) { d[j] = s[j] - k * q[j]; }
        }
      }
      at += f;
    };
    for (std::size_t i = 0; i < chunks->size(); ++i) {
      lay((*chunks)[i].data(), (*frames)[i], nullptr, 0.0f);
    }
    lay(video.data(), nf, v.size() == video.size() ? v.data() : nullptr,
        nt);
    rq.preview(std::move(lat), tf, done, total);
  };
  // Euler from 1 down to 0 over the schedule's times, the step to 0
  // committing unless `clean` holds it back.
  auto solve = [&](std::vector<float>* video, int nf,
                   const std::vector<float>* audio, int atok,
                   const float* source, bool clean) {
    std::vector<float> v;
    for (int i = S - 1; i >= 1; --i) {
      const float t = T[(std::size_t)i], nt = T[(std::size_t)i - 1];
      const bool commit = nt == 0.0f && !clean;
      // Editing's source rides the chunk's first evaluation alone.
      if (!forward(video->data(), nf, i, audio, atok,
                   i == S - 1 ? source : nullptr, commit, &v)) {
        return false;
      }
      const float d = (float)((double)nt - (double)t);
      if (bf16_loop) {
        for (std::size_t j = 0; j < video->size(); ++j) {
          (*video)[j] = (*video)[j] + bf16_(d * v[j]);
        }
      } else {
        for (std::size_t j = 0; j < video->size(); ++j) {
          (*video)[j] = (*video)[j] + d * v[j];
        }
      }
      if (!progress()) { return false; }
      preview(*video, nf, v, nt);
    }
    if (bf16_loop) {
      for (float& x : *video) { x = bf16_(x); }
    }
    if (clean) {
      if (!forward(video->data(), nf, 0, audio, atok, nullptr, true, &v)) {
        return false;
      }
      if (!progress()) { return false; }
      // The run's last forward may be this one: the committed chunk is
      // the clip so far (a preview at t = 0 is x itself).
      preview(*video, nf, v, 0.0f);
    }
    return true;
  };
  auto timelines = [&](int c) {
    // Chunk c's body time: chunk 0 (the picture) and chunk 1 at 0.
    const double t = std::max(0, c - 1) * 0.5;
    if (!rq.captions.empty()) {
      int i = std::max(cap_at, 0);
      while (i + 1 < (int)rq.captions.size() &&
             rq.captions[(std::size_t)i + 1].start <= t) {
        ++i;
      }
      const auto& seg = rq.captions[(std::size_t)i];
      if (!(seg.start <= t && t < seg.end)) {
        return fail(fmt("vidu-s3: the prompt timeline does not cover body "
                        "time {}", t)());
      }
      if (i != cap_at) {
        if (cap_at >= 0) { MetalViduS3Backbone::new_caption(*run); }
        cap_at = i;
        caption = seg.rows;
        caption_tokens = seg.tokens;
      }
    }
    const BackboneRequest::RefChange* change = nullptr;
    while (ref_next < rq.ref_changes.size() &&
           rq.ref_changes[ref_next].start <= t) {
      change = &rq.ref_changes[ref_next];
      ++ref_next;
    }
    if (change != nullptr) {
      if (c > 0) { MetalViduS3Backbone::new_references(*run); }
      refs = change->refs;
    }
    return true;
  };
  if (avatar) {
    if (!timelines(0)) { return false; }
    // The picture, committed at t = 0 with the first audio tokens.
    std::vector<float> head(rq.head, rq.head + (std::size_t)C * hw);
    const std::vector<float> au0 =
        cols_(rq.audio, AC, rq.audio_tokens, 0, kAudioHead);
    std::vector<float> v;
    if (!forward(head.data(), 1, 0, &au0, kAudioHead, nullptr, true, &v)) {
      return false;
    }
    chunks->push_back(std::move(head));
    frames->push_back(1);
    if (!progress()) { return false; }
    for (int c = 1; c < n; ++c) {
      if (!timelines(c)) { return false; }
      std::vector<float> video = chunk_noise_(gen, kAvatarFrames, h, w, C);
      if (bf16_loop) {
        for (float& x : video) { x = bf16_(x); }
      }
      const int a0 = kAudioHead + kAudioChunk * (c - 1);
      const std::vector<float> au =
          cols_(rq.audio, AC, rq.audio_tokens, a0, a0 + kAudioChunk);
      const bool clean = c <= (m.options().sink - 1) / kAvatarFrames;
      if (!solve(&video, kAvatarFrames, &au, kAudioChunk, nullptr, clean)) {
        return false;
      }
      chunks->push_back(std::move(video));
      frames->push_back(kAvatarFrames);
    }
    return true;
  }
  for (int c = 0; c < n; ++c) {
    std::vector<float> video = chunk_noise_(gen, 1, h, w, C);
    const std::vector<float> src =
        frames_(rq.source, C, rq.source_frames, hw, c, 1);
    if (!solve(&video, 1, nullptr, 0, src.data(), false)) { return false; }
    chunks->push_back(std::move(video));
    frames->push_back(1);
  }
  return true;
}

std::uint64_t
refiner_noise_seed(std::uint64_t seed, std::int64_t frame)
{
  const std::string key =
      fmt("astra-windowed-refiner-v1:{}:{}", seed, frame)();
  unsigned char d[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256(key.data(), (CC_LONG)key.size(), d);
  std::uint64_t v = 0;
  for (int i = 7; i >= 0; --i) { v = (v << 8) | d[i]; }
  return v & 0x7fffffffffffffffull;
}

int
refine_windows(const RefinerConfig& cfg, int chunks)
{
  if (chunks <= 0) { return 0; }
  return cfg.avatar() ? std::max(0, chunks - 1) : chunks;
}

bool
run_refiner(MetalViduS3Refiner& r, MetalViduS3Vae& vae,
            const RefineRequest& rq,
            const std::vector<std::vector<float>>& chunks,
            const std::vector<int>& frames, int h, int w,
            std::vector<float>* hr, std::string* err)
{
  auto fail = [&](const std::string& s) {
    if (err != nullptr) { *err = s; }
    return false;
  };
  if (err != nullptr) { err->clear(); }
  const RefinerConfig& cfg = r.config();
  const bool avatar = cfg.avatar();
  const int C = cfg.video_ch;
  const std::size_t hw = (std::size_t)h * w;
  const int H2 = 2 * h, W2 = 2 * w;
  const std::size_t hw2 = (std::size_t)H2 * W2;
  if (chunks.size() != frames.size() || chunks.empty()) {
    return fail("vidu-s3: no low-resolution chunks");
  }
  const int nw = refine_windows(cfg, (int)chunks.size());
  if (nw <= 0) { return fail("vidu-s3: too few chunks to refine"); }
  if (avatar && (rq.hr_ref == nullptr || rq.dac == nullptr)) {
    return fail("vidu-s3: an avatar refine takes its reference and audio");
  }
  // The refiner's scratch at the run's widest window, made ahead.
  r.reserve_scratch(h, w);
  // The windows' low-resolution frames.
  std::vector<std::vector<float>> win;
  std::vector<int> wt;
  if (avatar) {
    win.push_back(cat_(chunks[0], frames[0], chunks[1], frames[1], C, hw));
    wt.push_back(frames[0] + frames[1]);
    for (std::size_t i = 2; i < chunks.size(); ++i) {
      win.push_back(chunks[i]);
      wt.push_back(frames[i]);
    }
  } else {
    win = chunks;
    wt = frames;
  }
  int total_t = 0;
  for (const int t : wt) { total_t += t; }
  if (hr != nullptr) { hr->assign((std::size_t)C * total_t * hw2, 0.0f); }
  std::vector<float> ref;
  if (avatar) {
    ref.assign(rq.hr_ref, rq.hr_ref + (std::size_t)C * hw2);
  }
  std::vector<float> prev_lr, dac_tail, refined, pix;
  const int kOut = MetalViduS3Vae::kStride;
  const int PH = H2 * kOut, PW = W2 * kOut;
  const std::size_t plane = (std::size_t)PH * PW;
  bool decoding = false;
  int start = 0, out_t = 0, pix_frames = 0;
  struct End {
    MetalViduS3Vae& v;
    bool& on;
    ~End()
    {
      if (on) { v.decode_end(); }
    }
  } end{vae, decoding};
  // The report's clock: each part's seconds; the rest is the host's.
  using Clock = std::chrono::steady_clock;
  RefineTimes* tm = rq.times;
  auto since = [](Clock::time_point a) {
    return std::chrono::duration<double>(Clock::now() - a).count();
  };
  struct Rest {
    RefineTimes* tm;
    RefineTimes b;   // the parts before this call
    Clock::time_point t0;
    ~Rest()
    {
      if (tm == nullptr) { return; }
      const double all =
          std::chrono::duration<double>(Clock::now() - t0).count();
      tm->host_s += all - (tm->refine_s - b.refine_s) -
                    (tm->decode_s - b.decode_s) -
                    (tm->encode_s - b.encode_s) -
                    (tm->frames_s - b.frames_s);
    }
  } rest{tm, tm != nullptr ? *tm : RefineTimes{}, Clock::now()};
  for (int i = 0; i < nw; ++i) {
    const bool first = i == 0;
    const int T = wt[(std::size_t)i];
    if (avatar && (T - (int)first < 1 || T - (int)first > 3)) {
      return fail("vidu-s3: an avatar window takes 1-3 body frames");
    }
    if (!avatar && T != 1) {
      return fail("vidu-s3: editing refines one frame a window");
    }
    const int prefix = (avatar || !first) ? 1 : 0;
    const std::vector<float> lr =
        first ? win[(std::size_t)i]
              : cat_(prev_lr, 1, win[(std::size_t)i], T, C, hw);
    const int LT = first ? T : T + 1;
    const int first_new = start + ((avatar && first) ? 1 : 0);
    // Each new frame's noise from its own seed.
    const int nnew = LT - prefix;
    std::vector<float> noise((std::size_t)C * nnew * hw2);
    for (int o = 0; o < nnew; ++o) {
      TorchCpuRandn g(refiner_noise_seed(rq.seed, first_new + o));
      const std::vector<float> f = g.randn((std::size_t)C * hw2);
      for (int c = 0; c < C; ++c) {
        std::memcpy(noise.data() + ((std::size_t)c * nnew + o) * hw2,
                    f.data() + (std::size_t)c * hw2, hw2 * 4);
      }
    }
    // Avatar: the window's half second of DAC rows, the last two of the
    // previous window's ahead of them.
    std::vector<float> audio;
    int atok = 0;
    if (avatar) {
      const int count = (25 * (T - (int)first) + 1) / 3;
      const int a0 = kAudioHead + kAudioChunk * i;
      if (a0 + count > rq.dac_tokens) {
        return fail("vidu-s3: the audio is shorter than the video");
      }
      const std::vector<float> dac =
          cols_(rq.dac, cfg.dac_ch, rq.dac_tokens, a0, a0 + count);
      if (dac_tail.empty()) {
        audio = dac;
        atok = count;
      } else {
        audio.resize((std::size_t)cfg.dac_ch * (count + 2));
        for (int c = 0; c < cfg.dac_ch; ++c) {
          float* d = audio.data() + (std::size_t)c * (count + 2);
          std::memcpy(d, dac_tail.data() + (std::size_t)c * 2, 8);
          std::memcpy(d + 2, dac.data() + (std::size_t)c * count,
                      (std::size_t)count * 4);
        }
        atok = count + 2;
      }
      dac_tail = cols_(dac.data(), cfg.dac_ch, count, count - 2, count);
    }
    MetalViduS3Refiner::Input in;
    in.lr = lr.data();
    in.T = LT;
    in.h = h;
    in.w = w;
    in.prefix = prefix;
    in.ref = prefix ? ref.data() : nullptr;
    in.noise = noise.data();
    in.audio = avatar ? audio.data() : nullptr;
    in.audio_tokens = atok;
    in.sel = avatar ? 1 : LT - 1;
    {
      const auto a = Clock::now();
      const std::uint64_t f0 = r.flops_counted();
      if (!r.refine(in, &refined, err)) { return false; }
      if (tm != nullptr) {
        tm->refine_s += since(a);
        tm->refine_flops += r.flops_counted() - f0;
        ++tm->windows;
      }
    }
    // What the window makes: every frame on Avatar's first, else the new.
    const int keep0 = (avatar && first) ? 0 : prefix;
    const int nk = LT - keep0;
    for (int c = 0; hr != nullptr && c < C; ++c) {
      std::memcpy(hr->data() + ((std::size_t)c * total_t + out_t) * hw2,
                  refined.data() + ((std::size_t)c * LT + keep0) * hw2,
                  (std::size_t)nk * hw2 * 4);
    }
    const bool last = i + 1 == nw;
    // The decode: a window's frames are needed before the next window's
    // reference, so it runs here (the last one only when asked for).
    if (!last || rq.frames) {
      if (!decoding) {
        if (!vae.decode_begin(H2, W2, err)) { return false; }
        decoding = true;
      }
      std::vector<float> z((std::size_t)C * hw2);
      std::vector<float> lastpix;
      for (int f = 0; f < nk; ++f) {
        for (int c = 0; c < C; ++c) {
          std::memcpy(z.data() + (std::size_t)c * hw2,
                      refined.data() + ((std::size_t)c * LT + keep0 + f) *
                                           hw2,
                      hw2 * 4);
        }
        pix.resize((std::size_t)3 * 4 * plane);
        int got = 0;
        {
          const auto a = Clock::now();
          const std::uint64_t f0 = vae.flops_counted();
          if (!vae.decode_frame(z.data(), pix.data(), &got, err)) {
            return false;
          }
          if (tm != nullptr) {
            tm->decode_s += since(a);
            tm->decode_flops += vae.flops_counted() - f0;
            tm->decoded += got;
          }
        }
        if (rq.frames) {
          const auto a = Clock::now();
          if (!rq.frames(pix.data(), pix_frames, got, PH, PW)) {
            return fail("");
          }
          if (tm != nullptr) { tm->frames_s += since(a); }
        }
        pix_frames += got;
        if (f + 1 == nk && !last) {
          // The window's last decoded frame, encoded again: the next
          // window's reference.
          lastpix.resize((std::size_t)3 * plane);
          for (int c = 0; c < 3; ++c) {
            std::memcpy(lastpix.data() + (std::size_t)c * plane,
                        pix.data() + ((std::size_t)c * got + got - 1) * plane,
                        plane * 4);
          }
        }
      }
      if (!last) {
        ref.resize((std::size_t)C * hw2);
        const auto a = Clock::now();
        const std::uint64_t f0 = vae.flops_counted();
        if (!vae.encode_image(lastpix.data(), PH, PW, ref.data(), err)) {
          return false;
        }
        if (tm != nullptr) {
          tm->encode_s += since(a);
          tm->encode_flops += vae.flops_counted() - f0;
        }
      }
    }
    prev_lr = frames_(win[(std::size_t)i].data(), C, T, hw, T - 1, 1);
    start += T;
    out_t += nk;
    if (rq.progress && !rq.progress(i + 1, nw)) { return fail(""); }
  }
  return true;
}

}  // namespace vidu_s3
}  // namespace genai
}  // namespace vpipe
