#include "stages/mesh/png-codec.h"

#include <zlib.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <utility>

namespace vpipe::mesh {

namespace {

bool
fail_(std::string* err, std::string m)
{
  if (err != nullptr) { *err = std::move(m); }
  return false;
}

void
be32_(std::vector<std::uint8_t>* o, std::uint32_t v)
{
  o->push_back((std::uint8_t)(v >> 24));
  o->push_back((std::uint8_t)(v >> 16));
  o->push_back((std::uint8_t)(v >> 8));
  o->push_back((std::uint8_t)v);
}

std::uint32_t
rd32_(const std::uint8_t* p)
{
  return (std::uint32_t)p[0] << 24 | (std::uint32_t)p[1] << 16
       | (std::uint32_t)p[2] << 8 | p[3];
}

void
chunk_(std::vector<std::uint8_t>* o, const char type[4],
       const std::uint8_t* data, std::size_t n)
{
  be32_(o, (std::uint32_t)n);
  const std::size_t at = o->size();
  o->insert(o->end(), type, type + 4);
  if (n > 0) { o->insert(o->end(), data, data + n); }
  const std::uint32_t crc = (std::uint32_t)crc32(
      0, o->data() + at, (uInt)(n + 4));
  be32_(o, crc);
}

int
paeth_(int a, int b, int c)
{
  const int p = a + b - c;
  const int pa = std::abs(p - a), pb = std::abs(p - b), pc = std::abs(p - c);
  if (pa <= pb && pa <= pc) { return a; }
  return pb <= pc ? b : c;
}

}  // namespace

bool
png_encode(const std::uint8_t* planar, int C, int H, int W, int level,
           std::vector<std::uint8_t>* out, std::string* err)
{
  if (C < 1 || C > 4 || H <= 0 || W <= 0) {
    return fail_(err, "a PNG takes 1..4 channels of a positive size");
  }
  const std::size_t stride = (std::size_t)W * C;
  const std::size_t plane = (std::size_t)H * W;
  std::vector<std::uint8_t> raw((stride + 1) * (std::size_t)H);
  std::vector<std::uint8_t> prev(stride, 0), cur(stride), cand(stride);
  std::vector<std::uint8_t> best(stride);
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      for (int c = 0; c < C; ++c) {
        cur[(std::size_t)x * C + c] =
            planar[c * plane + (std::size_t)y * W + x];
      }
    }
    // Each filter, kept by the least sum of |signed byte|.
    std::uint64_t best_cost = ~0ull;
    int best_f = 0;
    for (int f = 0; f < 5; ++f) {
      std::uint64_t cost = 0;
      for (std::size_t i = 0; i < stride; ++i) {
        const int a = i >= (std::size_t)C ? cur[i - C] : 0;
        const int b = prev[i];
        const int cc = i >= (std::size_t)C ? prev[i - C] : 0;
        int v = cur[i];
        switch (f) {
          case 1: v -= a; break;
          case 2: v -= b; break;
          case 3: v -= (a + b) / 2; break;
          case 4: v -= paeth_(a, b, cc); break;
          default: break;
        }
        cand[i] = (std::uint8_t)v;
        cost += (std::uint64_t)std::abs((int)(std::int8_t)cand[i]);
      }
      if (cost < best_cost) {
        best_cost = cost;
        best_f = f;
        best.swap(cand);
      }
    }
    std::uint8_t* row = raw.data() + (stride + 1) * (std::size_t)y;
    row[0] = (std::uint8_t)best_f;
    std::memcpy(row + 1, best.data(), stride);
    prev.swap(cur);
  }
  uLongf zlen = compressBound((uLong)raw.size());
  std::vector<std::uint8_t> z(zlen);
  if (compress2(z.data(), &zlen, raw.data(), (uLong)raw.size(),
                std::clamp(level, 0, 9)) != Z_OK) {
    return fail_(err, "zlib refused to compress the rows");
  }
  z.resize(zlen);

  out->clear();
  out->reserve(z.size() + 64);   // grown by doubling it held 2x itself
  static const std::uint8_t kSig[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A,
                                       0x1A, 0x0A};
  out->insert(out->end(), kSig, kSig + 8);
  std::uint8_t ihdr[13];
  ihdr[0] = (std::uint8_t)(W >> 24); ihdr[1] = (std::uint8_t)(W >> 16);
  ihdr[2] = (std::uint8_t)(W >> 8);  ihdr[3] = (std::uint8_t)W;
  ihdr[4] = (std::uint8_t)(H >> 24); ihdr[5] = (std::uint8_t)(H >> 16);
  ihdr[6] = (std::uint8_t)(H >> 8);  ihdr[7] = (std::uint8_t)H;
  ihdr[8] = 8;
  static const std::uint8_t kType[5] = {0, 0, 4, 2, 6};
  ihdr[9] = kType[C];
  ihdr[10] = ihdr[11] = ihdr[12] = 0;
  chunk_(out, "IHDR", ihdr, 13);
  chunk_(out, "IDAT", z.data(), z.size());
  chunk_(out, "IEND", nullptr, 0);
  return true;
}

bool
png_decode(const std::uint8_t* bytes, std::size_t n,
           std::vector<std::uint8_t>* planar, int* Co, int* Ho, int* Wo,
           std::string* err)
{
  static const std::uint8_t kSig[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A,
                                       0x1A, 0x0A};
  if (n < 8 || std::memcmp(bytes, kSig, 8) != 0) {
    return fail_(err, "not a PNG");
  }
  std::size_t off = 8;
  int W = 0, H = 0, depth = 0, type = -1, interlace = 0;
  std::vector<std::uint8_t> idat, plte, trns;
  while (off + 12 <= n) {
    const std::uint32_t len = rd32_(bytes + off);
    const char* t = reinterpret_cast<const char*>(bytes + off + 4);
    if (off + 12 + (std::size_t)len > n) {
      return fail_(err, "a PNG chunk runs past the file");
    }
    const std::uint8_t* d = bytes + off + 8;
    if (std::memcmp(t, "IHDR", 4) == 0 && len >= 13) {
      W = (int)rd32_(d);
      H = (int)rd32_(d + 4);
      depth = d[8];
      type = d[9];
      interlace = d[12];
    } else if (std::memcmp(t, "PLTE", 4) == 0) {
      plte.assign(d, d + len);
    } else if (std::memcmp(t, "tRNS", 4) == 0) {
      trns.assign(d, d + len);
    } else if (std::memcmp(t, "IDAT", 4) == 0) {
      idat.insert(idat.end(), d, d + len);
    } else if (std::memcmp(t, "IEND", 4) == 0) {
      break;
    }
    off += 12 + (std::size_t)len;
  }
  if (W <= 0 || H <= 0 || type < 0) {
    return fail_(err, "a PNG without a header");
  }
  if (interlace != 0) { return fail_(err, "an interlaced PNG"); }
  int samples = 0;
  switch (type) {
    case 0: samples = 1; break;
    case 2: samples = 3; break;
    case 3: samples = 1; break;
    case 4: samples = 2; break;
    case 6: samples = 4; break;
    default: return fail_(err, "a PNG colour type this codec does not know");
  }
  if (!(depth == 8 || depth == 16 || (type == 3 && depth <= 8))) {
    return fail_(err, "a PNG bit depth this codec does not read");
  }
  const std::size_t bits_px = (std::size_t)samples * depth;
  const std::size_t stride = ((std::size_t)W * bits_px + 7) / 8;
  const std::size_t bpp = std::max<std::size_t>(1, bits_px / 8);
  std::vector<std::uint8_t> raw((stride + 1) * (std::size_t)H);
  uLongf rlen = (uLongf)raw.size();
  if (uncompress(raw.data(), &rlen, idat.data(), (uLong)idat.size()) != Z_OK
      || rlen != raw.size()) {
    return fail_(err, "a PNG's image data does not inflate to its size");
  }
  // Unfilter in place.
  std::vector<std::uint8_t> zero(stride, 0);
  for (int y = 0; y < H; ++y) {
    std::uint8_t* row = raw.data() + (stride + 1) * (std::size_t)y;
    const std::uint8_t f = row[0];
    std::uint8_t* cur = row + 1;
    const std::uint8_t* up =
        y > 0 ? raw.data() + (stride + 1) * (std::size_t)(y - 1) + 1
              : zero.data();
    for (std::size_t i = 0; i < stride; ++i) {
      const int a = i >= bpp ? cur[i - bpp] : 0;
      const int b = up[i];
      const int c = i >= bpp ? up[i - bpp] : 0;
      switch (f) {
        case 0: break;
        case 1: cur[i] = (std::uint8_t)(cur[i] + a); break;
        case 2: cur[i] = (std::uint8_t)(cur[i] + b); break;
        case 3: cur[i] = (std::uint8_t)(cur[i] + (a + b) / 2); break;
        case 4: cur[i] = (std::uint8_t)(cur[i] + paeth_(a, b, c)); break;
        default: return fail_(err, "a PNG row with an unknown filter");
      }
    }
  }
  // To planar 8 bits.
  int C = samples;
  if (type == 3) { C = trns.empty() ? 3 : 4; }
  const bool grey_key = type == 0 && trns.size() >= 2;
  const bool rgb_key = type == 2 && trns.size() >= 6;
  if (grey_key) { C = 2; }
  if (rgb_key) { C = 4; }
  const std::size_t plane = (std::size_t)H * W;
  planar->assign(plane * C, 0);
  for (int y = 0; y < H; ++y) {
    const std::uint8_t* row = raw.data() + (stride + 1) * (std::size_t)y + 1;
    for (int x = 0; x < W; ++x) {
      const std::size_t px = (std::size_t)y * W + x;
      if (type == 3) {
        std::size_t ix = 0;
        if (depth == 8) {
          ix = row[x];
        } else {
          const std::size_t bit = (std::size_t)x * depth;
          ix = (row[bit / 8] >> (8 - depth - bit % 8)) & ((1u << depth) - 1);
        }
        if (ix * 3 + 2 >= plte.size()) {
          return fail_(err, "a PNG palette index past the palette");
        }
        for (int c = 0; c < 3; ++c) {
          (*planar)[c * plane + px] = plte[ix * 3 + c];
        }
        if (C == 4) {
          (*planar)[3 * plane + px] = ix < trns.size() ? trns[ix] : 255;
        }
        continue;
      }
      std::uint16_t s16[4] = {0, 0, 0, 0};
      for (int c = 0; c < samples; ++c) {
        if (depth == 8) {
          s16[c] = row[(std::size_t)x * samples + c];
        } else {
          const std::uint8_t* q = row + ((std::size_t)x * samples + c) * 2;
          s16[c] = (std::uint16_t)(q[0] << 8 | q[1]);
        }
      }
      for (int c = 0; c < samples; ++c) {
        (*planar)[c * plane + px] = depth == 8
            ? (std::uint8_t)s16[c]
            : (std::uint8_t)((s16[c] * 255u + 32767u) / 65535u);
      }
      if (grey_key || rgb_key) {
        bool match = true;
        for (int c = 0; c < samples; ++c) {
          const std::uint16_t k = (std::uint16_t)(trns[c * 2] << 8
                                                  | trns[c * 2 + 1]);
          match = match && s16[c] == k;
        }
        (*planar)[(C - 1) * plane + px] = match ? 0 : 255;
      }
    }
  }
  *Co = C;
  *Ho = H;
  *Wo = W;
  return true;
}

}  // namespace vpipe::mesh
