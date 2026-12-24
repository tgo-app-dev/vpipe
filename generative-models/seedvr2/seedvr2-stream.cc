#include "generative-models/seedvr2/seedvr2-stream.h"

#include "common/vpipe-format.h"
#include "generative-models/shared/torch-randn.h"
#include "stages/wavelet-color-fix.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

namespace vpipe {
namespace genai {

using metal_compute::SharedBuffer;

namespace {

constexpr int kLatent = 16;

// Times a call and the GFLOP its tally counted.
struct Clock {
  Seedvr2Stream::Meter& m;
  const GpuFlopsTally& t;
  std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
  std::uint64_t f0 = t.flushed();
  ~Clock()
  {
    m.s += std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                         t0).count();
    m.gflop += (double)(t.flushed() - f0) * 1e-9;
  }
};

// ComfyUI's _seedvr2_chunk_crossfade_weights, in float32 as torch runs
// it: the previous chunk's weights over `n` overlapped latents.
std::vector<float>
crossfade(int n)
{
  std::vector<float> w((std::size_t)n);
  for (int i = 0; i < n; ++i) {
    // torch.linspace(0, 1, n) in float32 (two-sided).
    float r;
    if (n == 1) {
      r = 0.0f;
    } else {
      const float step = 1.0f / (float)(n - 1);
      r = i < n / 2 ? step * (float)i : 1.0f - step * (float)(n - 1 - i);
    }
    r = (r - 1.0f / 3.0f) / (1.0f / 3.0f);
    r = std::clamp(r, 0.0f, 1.0f);
    w[(std::size_t)i] = 0.5f + 0.5f * std::cos((float)M_PI * r);
  }
  return w;
}

}  // namespace

Seedvr2Stream::Seedvr2Stream(MetalSeedVr2Dit* dit, MetalSeedVr2Vae* vae,
                             metal_compute::MetalCompute* mc,
                             const Options& o)
  : _dit(dit), _vae(vae), _mc(mc), _o(o)
{
  if (_o.color == Color::kWavelet) {
    _wave = std::make_unique<WaveletColorFix>(mc);
  }
}

Seedvr2Stream::~Seedvr2Stream() = default;

std::uint64_t
Seedvr2Stream::run_bytes(const MetalSeedVr2Dit::Config& dit, int h, int w,
                         int chunk_latents, int frames, Color color, int tile,
                         int tile_overlap)
{
  const int H = (h + 15) / 16 * 16, W = (w + 15) / 16 * 16;
  const int lh = H / 8, lw = W / 8;
  const int lat_total = frames <= 1 ? 1 : (std::max(frames, 5) - 1) / 4 + 1;
  const int tc = chunk_latents <= 0 ? lat_total
                                    : std::min(chunk_latents, lat_total);
  MetalSeedVr2Dit::Grid g;
  g.t = tc;
  g.h = lh;
  g.w = lw;
  const std::uint64_t latent = (std::uint64_t)kLatent * lh * lw * 4;
  std::uint64_t b = MetalSeedVr2Dit::scratch_bytes(dit, g);
  // The VAE: its shared activations at the largest tile, and every tile's
  // own windows (and the session's frame or latent staged).
  const int ti = tile > 0 ? tile : 1 << 30;
  const int ov = std::min(tile_overlap, std::max(0, ti - 1));
  const std::vector<Tile> et = tiles_(H, W, ti, ti, ov, ov, 1, 8, 0, 0);
  const int lt = std::max(1, ti / 8);
  const int lo = std::min(ov / 8, std::max(0, lt - 1));
  const std::vector<Tile> dt = tiles_(lh, lw, lt, lt, lo, lo, 8, 1, 0, 0);
  std::uint64_t eb = 0, ew = 0, db = 0, dw = 0;
  for (const Tile& t : et) {
    std::uint64_t bb = 0, ww = 0;
    MetalSeedVr2Vae::encode_parts(frames, t.y1 - t.y0, t.x1 - t.x0, &bb, &ww);
    eb = std::max(eb, bb);
    ew += ww;
  }
  for (const Tile& t : dt) {
    std::uint64_t bb = 0, ww = 0;
    MetalSeedVr2Vae::decode_parts(lat_total, t.y1 - t.y0, t.x1 - t.x0, &bb,
                                  &ww);
    db = std::max(db, bb);
    dw += ww;
  }
  // The two passes run one after the other on one shared pool, which keeps
  // the larger set of each name: booked as both.
  b += eb + ew + db + dw;
  if (et.size() > 1 || dt.size() > 1) {
    // The tiled frame's accumulators: four decoded frames and the count,
    // a latent and its count, a tile's input.
    b += (std::uint64_t)(4 * 3 + 1) * H * W * 4 +
         (std::uint64_t)(kLatent + 1) * lh * lw * 4 +
         (std::uint64_t)3 * std::min(ti, H) * std::min(ti, W) * 4;
  }
  // The chunk's noise, condition and output; the latents and merged
  // latents a chunk and an overlap deep (the whole clip's without
  // chunking); the frames waiting: a decoded latent's four.
  b += 3 * latent * (std::uint64_t)tc;
  b += 2 * latent * (std::uint64_t)(chunk_latents <= 0 ? lat_total
                                                       : 2 * tc);
  const std::uint64_t frame = (std::uint64_t)3 * H * W * 4;
  b += 6 * frame;
  if (color != Color::kNone) {
    // The references held until their frames come out (a chunk's), and
    // the wavelet's four planes.
    b += frame * (std::uint64_t)(4 * tc + 1) + 4 * frame;
  }
  return b;
}

// ComfyUI's tiled_vae ranges and weights (comfy/ldm/seedvr/vae.py): tiles
// of `ti` at a stride of ti - ov, a last one no longer than the overlap
// dropped; each tile's output weighted by cosine ramps over `blend` rows /
// columns (at most half its own) where it meets a neighbour.
std::vector<Seedvr2Stream::Tile>
Seedvr2Stream::tiles_(int h, int w, int ti_h, int ti_w, int ov_h, int ov_w,
                      int out_scale_num, int out_scale_den, int blend_h,
                      int blend_w)
{
  std::vector<Tile> out;
  if (h <= ti_h && w <= ti_w) {
    Tile t;
    t.y0 = 0;
    t.y1 = h;
    t.x0 = 0;
    t.x1 = w;
    t.whole = true;
    out.push_back(std::move(t));
    return out;
  }
  const int sh = std::max(1, ti_h - ov_h), sw = std::max(1, ti_w - ov_w);
  auto ramp = [](int n) {
    std::vector<float> r((std::size_t)n);
    for (int i = 0; i < n; ++i) {
      float t;
      if (n == 1) {
        t = 0.0f;
      } else {
        const float step = 1.0f / (float)(n - 1);
        t = i < n / 2 ? step * (float)i : 1.0f - step * (float)(n - 1 - i);
      }
      r[(std::size_t)i] = 0.5f - 0.5f * std::cos(t * (float)M_PI);
    }
    return r;
  };
  for (int y = 0; y < h; y += sh) {
    const int ye = std::min(y + ti_h, h);
    if (y > 0 && ye - y <= ov_h) { continue; }
    for (int x = 0; x < w; x += sw) {
      const int xe = std::min(x + ti_w, w);
      if (x > 0 && xe - x <= ov_w) { continue; }
      Tile t;
      t.y0 = y;
      t.y1 = ye;
      t.x0 = x;
      t.x1 = xe;
      const int oh = (ye - y) * out_scale_num / out_scale_den;
      const int ow = (xe - x) * out_scale_num / out_scale_den;
      t.wy.assign((std::size_t)oh, 1.0f);
      t.wx.assign((std::size_t)ow, 1.0f);
      const int ch = std::min(blend_h, oh / 2), cw = std::min(blend_w, ow / 2);
      if (ch > 0) {
        const std::vector<float> r = ramp(ch);
        for (int i = 0; i < ch; ++i) {
          if (y > 0) { t.wy[(std::size_t)i] = r[(std::size_t)i]; }
          if (ye < h) {
            t.wy[(std::size_t)(oh - ch + i)] = 1.0f - r[(std::size_t)i];
          }
        }
      }
      if (cw > 0) {
        const std::vector<float> r = ramp(cw);
        for (int i = 0; i < cw; ++i) {
          if (x > 0) { t.wx[(std::size_t)i] = r[(std::size_t)i]; }
          if (xe < w) {
            t.wx[(std::size_t)(ow - cw + i)] = 1.0f - r[(std::size_t)i];
          }
        }
      }
      out.push_back(std::move(t));
    }
  }
  return out;
}

bool
Seedvr2Stream::begin_tiles_(bool encoder, bool single, std::string* err)
{
  std::vector<Tile>& ts = encoder ? _etiles : _dtiles;
  const int ti = _o.tile > 0 ? _o.tile : 1 << 30;
  const int ov = std::min(_o.tile_overlap, std::max(0, ti - 1));
  if (encoder) {
    ts = tiles_(_H, _W, ti, ti, ov, ov, 1, 8, ov / 8, ov / 8);
  } else {
    const int lt = std::max(1, ti / 8);
    const int lo = std::min(ov / 8, std::max(0, lt - 1));
    ts = tiles_(_H / 8, _W / 8, lt, lt, lo, lo, 8, 1, lo * 8, lo * 8);
  }
  if (!encoder && !ts.front().whole) {
    // The output's count of weights, the same for every frame.
    _fcnt.assign((std::size_t)_H * _W, 0.0f);
    for (const Tile& t : ts) {
      for (std::size_t y = 0; y < t.wy.size(); ++y) {
        for (std::size_t x = 0; x < t.wx.size(); ++x) {
          _fcnt[(std::size_t)(8 * t.y0 + y) * _W + 8 * t.x0 + x] +=
              t.wy[y] * t.wx[x];
        }
      }
    }
  }
  for (Tile& t : ts) {
    const int sc = encoder ? 1 : 8;
    t.s = _vae->begin(encoder, sc * (t.y1 - t.y0), sc * (t.x1 - t.x0), single,
                      err);
    if (!t.s) { return false; }
  }
  return true;
}

bool
Seedvr2Stream::encode_(const float* p01, std::string* err)
{
  if (_etiles.empty() && !begin_tiles_(true, _single, err)) { return false; }
  const int lh = _H / 8, lw = _W / 8;
  const std::size_t lplane = (std::size_t)lh * lw;
  std::vector<float> lat((std::size_t)kLatent * lplane, 0.0f);
  std::vector<float> cnt;
  bool any = false;
  for (Tile& t : _etiles) {
    const int th = t.y1 - t.y0, tw = t.x1 - t.x0;
    _px.resize((std::size_t)3 * th * tw);
    for (int c = 0; c < 3; ++c) {
      for (int y = 0; y < th; ++y) {
        const float* sr = p01 + ((std::size_t)c * _H + t.y0 + y) * _W + t.x0;
        float* d = _px.data() + ((std::size_t)c * th + y) * tw;
        for (int x = 0; x < tw; ++x) { d[x] = sr[x] * 2.0f - 1.0f; }
      }
    }
    bool emitted = false;
    Clock ck{_m_enc, _vae->gpu_flops()};
    if (t.whole) {
      if (!_vae->encode_push(t.s, _px.data(), lat.data(), &emitted, err)) {
        return false;
      }
      any = emitted;
      continue;
    }
    const int oh = th / 8, ow = tw / 8;
    _tl.resize((std::size_t)kLatent * oh * ow);
    if (!_vae->encode_push(t.s, _px.data(), _tl.data(), &emitted, err)) {
      return false;
    }
    if (!emitted) { continue; }
    any = true;
    if (cnt.empty()) { cnt.assign(lplane, 0.0f); }
    accumulate_(t, _tl.data(), kLatent, oh, ow, t.y0 / 8, t.x0 / 8, lh, lw,
                lat.data(), cnt.data());
  }
  if (!any) { return true; }
  if (!cnt.empty()) { normalize_(lat.data(), kLatent, lplane, cnt.data()); }
  _lat.push_back(std::move(lat));
  return true;
}

// result[..., ys:ye, xs:xe] += tile * (w_h x w_w); count += the weight.
void
Seedvr2Stream::accumulate_(const Tile& t, const float* src, int C, int oh,
                           int ow, int ys, int xs, int H, int W, float* acc,
                           float* cnt)
{
  const std::size_t plane = (std::size_t)H * W;
  for (int y = 0; y < oh; ++y) {
    for (int x = 0; x < ow; ++x) {
      const float fw = t.wy[(std::size_t)y] * t.wx[(std::size_t)x];
      const std::size_t o = (std::size_t)(ys + y) * W + (xs + x);
      for (int c = 0; c < C; ++c) {
        acc[c * plane + o] += src[((std::size_t)c * oh + y) * ow + x] * fw;
      }
      if (cnt != nullptr) { cnt[o] += fw; }
    }
  }
}

void
Seedvr2Stream::normalize_(float* acc, int C, std::size_t plane,
                          const float* cnt)
{
  for (int c = 0; c < C; ++c) {
    for (std::size_t i = 0; i < plane; ++i) {
      acc[c * plane + i] /= std::max(cnt[i], 1e-6f);
    }
  }
}

bool
Seedvr2Stream::push(const float* frame, int h, int w, std::string* err,
                    const std::function<bool()>& stop)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = m; }
    return false;
  };
  if (_finished) { return fail("seedvr2: the stream has ended"); }
  if (h < 2 || w < 2) { return fail("seedvr2: a frame is 2 x 2 at least"); }
  // A stop heard: no frame is taken (each would cost a VAE encode).
  if (stop && stop()) { return true; }
  if (_in == 0) {
    _h = h;
    _w = w;
    _H = (h + 15) / 16 * 16;
    _W = (w + 15) / 16 * 16;
  } else if (h != _h || w != _w) {
    return fail(fmt("seedvr2: frame {} is {} x {}, the stream's {} x {}",
                    _in, w, h, _w, _h)());
  }
  // Clamped and zero-padded bottom / right (SeedVR2Preprocess).
  const std::size_t plane = (std::size_t)_H * _W;
  _last.assign(3 * plane, 0.0f);
  for (int c = 0; c < 3; ++c) {
    for (int y = 0; y < h; ++y) {
      const float* s = frame + ((std::size_t)c * h + y) * w;
      float* d = _last.data() + c * plane + (std::size_t)y * _W;
      for (int x = 0; x < w; ++x) { d[x] = std::clamp(s[x], 0.0f, 1.0f); }
    }
  }
  if (_o.color != Color::kNone) {
    _refs.emplace_back(frame, frame + (std::size_t)3 * h * w);
  }
  ++_in;
  if (_in == 1) {
    _first = _last;
    return true;
  }
  if (_etiles.empty()) {
    _single = false;
    if (!encode_(_first.data(), err)) { return false; }
    _first.clear();
    _first.shrink_to_fit();
  }
  if (!encode_(_last.data(), err)) { return false; }
  encode_progress_();
  if (stop && stop()) { return true; }
  return chunks_(false, err, stop);
}

std::int64_t
Seedvr2Stream::first_frame_(int start) const
{
  return start <= 0 ? 0 : 4 * (std::int64_t)start - 3;
}

std::int64_t
Seedvr2Stream::last_frame_(int end) const
{
  const std::int64_t l = end <= 1 ? 0 : 4 * ((std::int64_t)end - 1);
  return std::max<std::int64_t>(0, std::min<std::int64_t>(l, _in - 1));
}

// The frames read toward the next chunk: its first to its last, as many
// of them encoded as are in.
void
Seedvr2Stream::encode_progress_()
{
  if (!_progress) { return; }
  const int cl = _o.chunk_latents;
  const std::int64_t f0 = first_frame_(_next_start);
  if (cl <= 0) {
    _progress(Step::kEncode, (int)(_in - f0), 0, f0, _in - 1);
    return;
  }
  const std::int64_t f1 = 4 * ((std::int64_t)_next_start + cl - 1);
  const std::int64_t have = std::min<std::int64_t>(_in - 1, f1);
  _progress(Step::kEncode, (int)std::max<std::int64_t>(0, have - f0 + 1),
            (int)(f1 - f0 + 1), f0, f1);
}

bool
Seedvr2Stream::finish(std::string* err, const std::function<bool()>& stop)
{
  if (_finished) { return true; }
  if (stop && stop()) { return true; }   // no padding encoded for nothing
  _finished = true;
  if (_in == 0) { return true; }
  if (_in == 1) {
    _single = true;
    if (!encode_(_first.data(), err)) { return false; }
  } else {
    // 1 + 4n frames: the last repeated (cut_videos).
    std::int64_t t = _in;
    const std::int64_t want = t <= 4 ? 5 : t + (4 - (t - 1) % 4) % 4;
    for (; t < want; ++t) {
      if (!encode_(_last.data(), err)) { return false; }
    }
  }
  // The last chunk read whole: its frames are all in -- only where it
  // will run (chunks_ stops where the chunk before ended with the clip:
  // with an overlap _next_start points back into it, and a bar would
  // open at 100% and close for nothing).
  const int have = _lat0 + (int)_lat.size();
  if (_progress && _in > 0 && !(_next_start > 0 && _filled >= have)) {
    const std::int64_t f0 = first_frame_(_next_start);
    if (f0 < _in) {
      _progress(Step::kEncode, (int)(_in - f0), (int)(_in - f0), f0,
                _in - 1);
    }
  }
  _etiles.clear();
  return chunks_(true, err, stop);
}

// Every chunk whose latents are in -- at the end, the last one too --
// restored and merged, and the latents no later chunk touches decoded.
bool
Seedvr2Stream::chunks_(bool final, std::string* err,
                       const std::function<bool()>& stop)
{
  const int have = _lat0 + (int)_lat.size();     // latents encoded
  const int lh = _H / 8, lw = _W / 8;
  const std::size_t plane = (std::size_t)lh * lw;
  const std::size_t lat_bytes = (std::size_t)kLatent * plane * 4;
  const int cl = _o.chunk_latents > 0 ? _o.chunk_latents : 0;
  while (true) {
    if (stop && stop()) { return true; }
    const int start = _next_start;
    int end;
    if (cl == 0) {
      // The whole clip, once it has ended.
      if (!final || _chunks_run > 0 || have == 0) { break; }
      end = have;
    } else {
      // A full chunk as soon as its latents are in; at the end, the short
      // last one -- unless the chunk before ended with the clip (the
      // reference's loop stops there).
      if (final && start > 0 && _filled >= have) { break; }
      if (start >= have) { break; }
      end = std::min(start + cl, have);
      if (!final && end - start < cl) { break; }
    }
    const int tc = end - start;
    // The chunk: its condition (the encoded latents) and its noise.
    const std::uint64_t bytes = (std::uint64_t)lat_bytes * tc;
    if (_cond.empty() || _cond.byte_size() < bytes) {
      _cond = _mc->make_shared_buffer(bytes);
      _noise = _mc->make_shared_buffer(bytes);
      _x0 = SharedBuffer();
      if (_cond.empty() || _noise.empty()) {
        if (err != nullptr) { *err = "seedvr2: out of memory"; }
        return false;
      }
    }
    float* cd = (float*)_cond.contents();
    for (int t = 0; t < tc; ++t) {
      const float* src = _lat[(std::size_t)(start + t - _lat0)].data();
      for (int c = 0; c < kLatent; ++c) {
        std::memcpy(cd + ((std::size_t)c * tc + t) * plane, src + c * plane,
                    plane * 4);
      }
    }
    {
      TorchCpuRandn g(_o.seed);
      const std::vector<float> nz = g.randn((std::size_t)kLatent * tc * plane);
      std::memcpy(_noise.contents(), nz.data(), nz.size() * 4);
    }
    MetalSeedVr2Dit::Grid gr;
    gr.t = tc;
    gr.h = lh;
    gr.w = lw;
    const std::int64_t f0 = first_frame_(start), f1 = last_frame_(end);
    {
      Clock ck{_m_dit, _dit->gpu_flops()};
      // A block at a time: counted, and a stop heard between blocks (the
      // forward abandoned, the chunk with it).
      bool stopped = false;
      auto after = [&](int done, int total) {
        if (_progress) {
          _progress(Step::kRestore, done, total, f0, f1);
        }
        // A forward done keeps its head: only a stop before its last
        // block abandons it.
        if (done < total && stop && stop()) {
          stopped = true;
          return false;
        }
        return true;
      };
      if (_progress) {
        _progress(Step::kRestore, 0, _dit->config().blocks, f0, f1);
      }
      if (!_dit->forward(_noise, _cond, gr, 1000.0f, true, &_x0, err,
                         after)) {
        return stopped;
      }
    }
    ++_chunks_run;
    // Merge (SeedVR2TemporalMerge): the overlap cross-faded, the rest
    // taken as it is.
    const float* x0 = (const float*)_x0.contents();
    const int fade = start == 0 ? 0 : std::min(_filled - start, tc);
    const std::vector<float> wv = fade > 0 ? crossfade(fade)
                                           : std::vector<float>();
    for (int t = 0; t < tc; ++t) {
      const int li = start + t;
      const std::size_t mi = (std::size_t)(li - _lat0);
      if (mi >= _merged.size()) {
        _merged.resize(mi + 1);
      }
      std::vector<float>& m = _merged[mi];
      if (m.empty()) { m.assign((std::size_t)kLatent * plane, 0.0f); }
      for (int c = 0; c < kLatent; ++c) {
        const float* s = x0 + ((std::size_t)c * tc + t) * plane;
        float* d = m.data() + (std::size_t)c * plane;
        if (t < fade) {
          const float a = wv[(std::size_t)t], b = 1.0f - a;
          for (std::size_t i = 0; i < plane; ++i) {
            d[i] = d[i] * a + s[i] * b;
          }
        } else {
          std::memcpy(d, s, plane * 4);
        }
      }
    }
    _filled = end;
    const int step = cl == 0 ? tc : cl - std::min(_o.overlap, cl - 1);
    _next_start = start + step;
    // Final: what the next chunk will not cross-fade.
    const bool last = final && end >= have;
    _final = last ? end : std::min(_next_start, end);
    if (!decode_(_final, err, stop)) { return false; }
    if (stop && stop()) { return true; }
    if (last) { break; }
  }
  // At the end every merged latent is final.
  if (final && !decode_(_filled, err, stop)) { return false; }
  return true;
}

bool
Seedvr2Stream::decode_(int upto, std::string* err,
                       const std::function<bool()>& stop)
{
  const int lh = _H / 8, lw = _W / 8;
  const std::size_t plane = (std::size_t)_H * _W;
  // Counted in the clip's frames: the first latent this call decodes to
  // the last's.
  const std::int64_t f0 = first_frame_(_decoded);
  const std::int64_t f1 = last_frame_(upto);
  auto told = [&] {
    if (_progress && upto > _decoded) {
      const std::int64_t at = first_frame_(_decoded);
      _progress(Step::kDecode, (int)std::max<std::int64_t>(0, at - f0),
                (int)(f1 - f0 + 1), f0, f1);
    }
  };
  told();
  while (_decoded < upto) {
    if (stop && stop()) { return true; }
    if (_dtiles.empty() && !begin_tiles_(false, _single, err)) {
      return false;
    }
    const std::size_t mi = (std::size_t)(_decoded - _lat0);
    const float* lat = _merged[mi].data();
    std::string e2;
    bool ok = true;
    int k0 = -1, made = 0;
    for (Tile& t : _dtiles) {
      Clock ck{_m_dec, _vae->gpu_flops()};
      if (t.whole) {
        if (!_vae->decode_push(t.s, lat,
                               [&](int k, const float* raw) {
                                 ok = emit_(k, raw, &e2);
                                 return ok;
                               },
                               err)) {
          return false;
        }
        continue;
      }
      // The tile's latent cut out, its frames weighted into the frame.
      const int th = t.y1 - t.y0, tw = t.x1 - t.x0;
      _tl.resize((std::size_t)kLatent * th * tw);
      for (int c = 0; c < kLatent; ++c) {
        for (int y = 0; y < th; ++y) {
          std::memcpy(_tl.data() + ((std::size_t)c * th + y) * tw,
                      lat + ((std::size_t)c * lh + t.y0 + y) * lw + t.x0,
                      (std::size_t)tw * 4);
        }
      }
      const bool first = &t == &_dtiles.front();
      if (!_vae->decode_push(
              t.s, _tl.data(),
              [&](int k, const float* raw) {
                if (k0 < 0) { k0 = k; }
                const int j = k - k0;
                if (first) {
                  if ((int)_facc.size() <= j) { _facc.resize(j + 1); }
                  _facc[(std::size_t)j].assign(3 * plane, 0.0f);
                  made = j + 1;
                }
                accumulate_(t, raw, 3, 8 * th, 8 * tw, 8 * t.y0, 8 * t.x0,
                            _H, _W, _facc[(std::size_t)j].data(),
                            nullptr);
                return true;
              },
              err)) {
        return false;
      }
    }
    // The frames this latent made, each its tiles' weighted mean.
    if (made > 0) {
      for (int j = 0; j < made && ok; ++j) {
        normalize_(_facc[(std::size_t)j].data(), 3, plane, _fcnt.data());
        ok = emit_(k0 + j, _facc[(std::size_t)j].data(), &e2);
      }
    }
    if (!ok) {
      if (err != nullptr) { *err = e2; }
      return false;
    }
    ++_decoded;
    if (_progress) {
      const std::int64_t at = _decoded >= upto
                                  ? f1 + 1 : first_frame_(_decoded);
      _progress(Step::kDecode, (int)std::max<std::int64_t>(0, at - f0),
                (int)(f1 - f0 + 1), f0, f1);
    }
  }
  // Latents decoded, and no chunk will read again: let them go.
  const int keep_from = std::min(_decoded, _next_start);
  while (_lat0 < keep_from && !_lat.empty() && !_merged.empty()) {
    _lat.erase(_lat.begin());
    _merged.erase(_merged.begin());
    ++_lat0;
  }
  return true;
}

// A decoded frame (raw, about -1..1, at the padded size) out, as
// VAEDecode and SeedVR2PostProcessing make it.
bool
Seedvr2Stream::emit_(int k, const float* raw, std::string* err)
{
  if (k >= _in) { return true; }            // a padding frame
  const int h = _h, w = _w;
  const int h2 = h - h % 2, w2 = w - w % 2;
  const std::size_t plane = (std::size_t)_H * _W;
  std::vector<float> img((std::size_t)3 * h * w);
  for (int c = 0; c < 3; ++c) {
    for (int y = 0; y < h; ++y) {
      const float* s = raw + c * plane + (std::size_t)y * _W;
      float* d = img.data() + ((std::size_t)c * h + y) * w;
      for (int x = 0; x < w; ++x) {
        d[x] = std::clamp((s[x] + 1.0f) / 2.0f, 0.0f, 1.0f);
      }
    }
  }
  if (_o.color != Color::kNone) {
    while (_ref0 < k && !_refs.empty()) {
      _refs.pop_front();
      ++_ref0;
    }
    if (_refs.empty() || _ref0 != k) {
      if (err != nullptr) { *err = "seedvr2: a frame's reference is gone"; }
      return false;
    }
    const std::vector<float>& ref = _refs.front();
    const std::size_t n = img.size();
    std::vector<float> rr(n);
    for (std::size_t i = 0; i < n; ++i) {
      img[i] = img[i] * 2.0f - 1.0f;
      rr[i] = ref[i] * 2.0f - 1.0f;
    }
    if (_o.color == Color::kWavelet) {
      const int maxd = std::max(1, std::min(h, w) / 8);
      if (!_wave->apply(img.data(), rr.data(), h, w, 5, err, maxd)) {
        return false;
      }
    } else {
      // AdaIN: each channel's mean and (population) standard deviation
      // moved to the reference's, eps 1e-5 under the root.
      const std::size_t pl = (std::size_t)h * w;
      for (int c = 0; c < 3; ++c) {
        float* x = img.data() + c * pl;
        const float* r = rr.data() + c * pl;
        double sx = 0, sr = 0;
        for (std::size_t i = 0; i < pl; ++i) { sx += x[i]; sr += r[i]; }
        const double mx = sx / (double)pl, mr = sr / (double)pl;
        double vx = 0, vr = 0;
        for (std::size_t i = 0; i < pl; ++i) {
          vx += (x[i] - mx) * (x[i] - mx);
          vr += (r[i] - mr) * (r[i] - mr);
        }
        const float dx = (float)std::sqrt(vx / (double)pl + 1e-5);
        const float dr = (float)std::sqrt(vr / (double)pl + 1e-5);
        for (std::size_t i = 0; i < pl; ++i) {
          x[i] = std::clamp((x[i] - (float)mx) / dx * dr + (float)mr, -1.0f,
                            1.0f);
        }
      }
    }
    for (float& v : img) { v = std::clamp((v + 1.0f) / 2.0f, 0.0f, 1.0f); }
  }
  // Even sides.
  std::vector<float> out((std::size_t)3 * h2 * w2);
  for (int c = 0; c < 3; ++c) {
    for (int y = 0; y < h2; ++y) {
      std::memcpy(out.data() + ((std::size_t)c * h2 + y) * w2,
                  img.data() + ((std::size_t)c * h + y) * w,
                  (std::size_t)w2 * 4);
    }
  }
  _ready.push_back(std::move(out));
  _ready_idx.push_back(k);
  return true;
}

bool
Seedvr2Stream::next(Frame* f)
{
  if (_ready.empty()) { return false; }
  _cur = std::move(_ready.front());
  _ready.pop_front();
  f->index = _ready_idx.front();
  _ready_idx.pop_front();
  f->h = _h - _h % 2;
  f->w = _w - _w % 2;
  f->px = _cur.data();
  ++_out_n;
  return true;
}

}  // namespace genai
}  // namespace vpipe
