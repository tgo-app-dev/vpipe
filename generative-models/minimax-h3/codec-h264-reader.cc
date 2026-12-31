#include "generative-models/minimax-h3/codec-h264-reader.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace vpipe {
namespace genai {
namespace codecopsd {

namespace {

#include "generative-models/minimax-h3/codec-h264-tables.inc"

// ---- the RBSP bit reader --------------------------------------------

struct Bits {
  std::vector<std::uint8_t> b;   // emulation prevention removed
  std::size_t pos = 0;           // in bits
  bool bad = false;

  int bit()
  {
    if (pos >= b.size() * 8) { bad = true; return 0; }
    const int v = (b[pos >> 3] >> (7 - (pos & 7))) & 1;
    ++pos;
    return v;
  }
  std::uint32_t u(int n)
  {
    std::uint32_t v = 0;
    for (int i = 0; i < n; ++i) { v = (v << 1) | (std::uint32_t)bit(); }
    return v;
  }
  std::uint32_t peek(int n) const
  {
    std::uint32_t v = 0;
    for (int i = 0; i < n; ++i) {
      const std::size_t p = pos + (std::size_t)i;
      const int bt = p < b.size() * 8 ? (b[p >> 3] >> (7 - (p & 7))) & 1 : 0;
      v = (v << 1) | (std::uint32_t)bt;
    }
    return v;
  }
  std::uint32_t ue()
  {
    int z = 0;
    while (bit() == 0) {
      if (bad || ++z > 31) { bad = true; return 0; }
    }
    return ((1u << z) - 1) + u(z);
  }
  std::int32_t se()
  {
    const std::uint32_t k = ue();
    return (k & 1) ? (std::int32_t)((k + 1) / 2) : -(std::int32_t)(k / 2);
  }
  bool aligned() const { return (pos & 7) == 0; }
  // More data before the stop bit: anything but a lone 1 then zeros.
  bool more_rbsp_data() const
  {
    std::size_t end = b.size();
    while (end > 0 && b[end - 1] == 0) { --end; }
    if (end == 0) { return false; }
    const std::uint8_t last = b[end - 1];
    int tz = 0;
    while (((last >> tz) & 1) == 0) { ++tz; }
    const std::size_t stop = (end - 1) * 8 + (std::size_t)(7 - tz);
    return pos < stop;
  }
};

// ---- parameter sets -------------------------------------------------

struct Sps {
  bool valid = false;
  int chroma_format_idc = 1;
  int log2_max_frame_num = 4;
  int poc_type = 0;
  int log2_max_poc_lsb = 4;
  bool delta_pic_order_always_zero = false;
  int mb_w = 0, mb_h = 0;
  bool frame_mbs_only = true;
};

struct Pps {
  bool valid = false;
  int sps_id = 0;
  bool cabac = false;
  bool bottom_field_pic_order = false;
  int num_ref_idx_l0 = 1;
  bool weighted_pred = false;
  int pic_init_qp = 26;
  bool deblocking_control = false;
  bool redundant_pic_cnt = false;
  bool transform_8x8 = false;
};

bool
skip_scaling_list_(Bits& r, int size, bool* nonflat)
{
  int last = 8, next = 8;
  for (int j = 0; j < size; ++j) {
    if (next != 0) {
      const int d = r.se();
      next = (last + d + 256) % 256;
      if (j != 0 || next != 0) { *nonflat = true; }
    }
    last = next == 0 ? last : next;
  }
  return !r.bad;
}

// ---- tables -----------------------------------------------------------

const int kZigzag4[16] = {0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14,
                          15};
const int kZigzag8[64] = {
    0,  1,  8,  16, 9,  2,  3,  10, 17, 24, 32, 25, 18, 11, 4,  5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6,  7,  14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63};
const int kV4[6][3] = {{10, 16, 13}, {11, 18, 14}, {13, 20, 16},
                       {14, 23, 18}, {16, 25, 20}, {18, 29, 23}};
const int kV8[6][6] = {{20, 18, 32, 19, 25, 24}, {22, 19, 35, 21, 28, 26},
                       {26, 23, 42, 24, 33, 31}, {28, 25, 45, 26, 35, 33},
                       {32, 28, 51, 30, 40, 38}, {36, 32, 58, 34, 46, 43}};
// CAVLC coded_block_pattern for ChromaArrayType 0 or 3.
const int kCbpIntraGray[16] = {15, 0, 7, 11, 13, 14, 3, 5,
                               10, 12, 1, 2, 4, 8, 6, 9};
const int kCbpInterGray[16] = {0, 1, 2, 4, 8, 3, 5, 10,
                               12, 15, 7, 11, 13, 14, 6, 9};

// CAVLC coeff_token [nC table][trailing ones][total coeff]: length, code.
const std::uint8_t kCtLen[3][4][17] = {
    {{1, 6, 8, 9, 10, 11, 13, 13, 13, 14, 14, 15, 15, 16, 16, 16, 16},
     {0, 2, 6, 8, 9, 10, 11, 13, 13, 14, 14, 15, 15, 15, 16, 16, 16},
     {0, 0, 3, 7, 8, 9, 10, 11, 13, 13, 14, 14, 15, 15, 16, 16, 16},
     {0, 0, 0, 5, 6, 7, 8, 9, 10, 11, 13, 14, 14, 15, 15, 16, 16}},
    {{2, 6, 6, 7, 8, 8, 9, 11, 11, 12, 12, 12, 13, 13, 13, 14, 14},
     {0, 2, 5, 6, 6, 7, 8, 9, 11, 11, 12, 12, 13, 13, 14, 14, 14},
     {0, 0, 3, 6, 6, 7, 8, 9, 11, 11, 12, 12, 13, 13, 13, 14, 14},
     {0, 0, 0, 4, 4, 5, 6, 6, 7, 9, 11, 11, 12, 13, 13, 13, 14}},
    {{4, 6, 6, 6, 7, 7, 7, 7, 8, 8, 9, 9, 9, 10, 10, 10, 10},
     {0, 4, 5, 5, 5, 5, 6, 6, 7, 8, 8, 9, 9, 9, 10, 10, 10},
     {0, 0, 4, 5, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 10},
     {0, 0, 0, 4, 4, 4, 4, 4, 5, 6, 7, 8, 8, 9, 10, 10, 10}}};
const std::uint8_t kCtCode[3][4][17] = {
    {{1, 5, 7, 7, 7, 7, 15, 11, 8, 15, 11, 15, 11, 15, 11, 7, 4},
     {0, 1, 4, 6, 6, 6, 6, 14, 10, 14, 10, 14, 10, 1, 14, 10, 6},
     {0, 0, 1, 5, 5, 5, 5, 5, 13, 9, 13, 9, 13, 9, 13, 9, 5},
     {0, 0, 0, 3, 3, 4, 4, 4, 4, 4, 12, 12, 8, 12, 8, 12, 8}},
    {{3, 11, 7, 7, 7, 4, 7, 15, 11, 15, 11, 8, 15, 11, 7, 9, 7},
     {0, 2, 7, 10, 6, 6, 6, 6, 14, 10, 14, 10, 14, 10, 11, 8, 6},
     {0, 0, 3, 9, 5, 5, 5, 5, 13, 9, 13, 9, 13, 9, 6, 10, 5},
     {0, 0, 0, 5, 4, 6, 8, 4, 4, 4, 12, 8, 12, 12, 8, 1, 4}},
    {{15, 15, 11, 8, 15, 11, 9, 8, 15, 11, 15, 11, 8, 13, 9, 5, 1},
     {0, 14, 15, 12, 10, 8, 14, 10, 14, 14, 10, 14, 10, 7, 12, 8, 4},
     {0, 0, 13, 14, 11, 9, 13, 9, 13, 10, 13, 9, 13, 9, 11, 7, 3},
     {0, 0, 0, 12, 11, 10, 9, 8, 13, 12, 12, 12, 8, 12, 10, 6, 2}}};
// total_zeros [total coeff - 1][total zeros].
const std::uint8_t kTzLen[15][16] = {
    {1, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 9},
    {3, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 6, 6, 6, 6},
    {4, 3, 3, 3, 4, 4, 3, 3, 4, 5, 5, 6, 5, 6},
    {5, 3, 4, 4, 3, 3, 3, 4, 3, 4, 5, 5, 5},
    {4, 4, 4, 3, 3, 3, 3, 3, 4, 5, 4, 5},
    {6, 5, 3, 3, 3, 3, 3, 3, 4, 3, 6},
    {6, 5, 3, 3, 3, 2, 3, 4, 3, 6},
    {6, 4, 5, 3, 2, 2, 3, 3, 6},
    {6, 6, 4, 2, 2, 3, 2, 5},
    {5, 5, 3, 2, 2, 2, 4},
    {4, 4, 3, 3, 1, 3},
    {4, 4, 2, 1, 3},
    {3, 3, 1, 2},
    {2, 2, 1},
    {1, 1}};
const std::uint8_t kTzCode[15][16] = {
    {1, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 1},
    {7, 6, 5, 4, 3, 5, 4, 3, 2, 3, 2, 3, 2, 1, 0},
    {5, 7, 6, 5, 4, 3, 4, 3, 2, 3, 2, 1, 1, 0},
    {3, 7, 5, 4, 6, 5, 4, 3, 3, 2, 2, 1, 0},
    {5, 4, 3, 7, 6, 5, 4, 3, 2, 1, 1, 0},
    {1, 1, 7, 6, 5, 4, 3, 2, 1, 1, 0},
    {1, 1, 5, 4, 3, 3, 2, 1, 1, 0},
    {1, 1, 1, 3, 3, 2, 2, 1, 0},
    {1, 0, 1, 3, 2, 1, 1, 1},
    {1, 0, 1, 3, 2, 1, 1},
    {0, 1, 1, 2, 1, 3},
    {0, 1, 1, 1, 1},
    {0, 1, 1, 1},
    {0, 1, 1},
    {0, 1}};
// run_before [min(zeros left, 7) - 1][run].
const std::uint8_t kRbLen[7][16] = {
    {1, 1}, {1, 2, 2}, {2, 2, 2, 2}, {2, 2, 2, 3, 3}, {2, 2, 3, 3, 3, 3},
    {2, 3, 3, 3, 3, 3, 3}, {3, 3, 3, 3, 3, 3, 3, 4, 5, 6, 7, 8, 9, 10, 11}};
const std::uint8_t kRbCode[7][16] = {
    {1, 0}, {1, 1, 0}, {3, 2, 1, 0}, {3, 2, 1, 1, 0}, {3, 2, 3, 2, 1, 0},
    {3, 0, 1, 3, 2, 5, 4}, {7, 6, 5, 4, 3, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1}};

// The CABAC block types of the reference decoder, which index its tables:
// a plane's blocks are `kind + 10 * plane` past luma's offsets below.
enum BlockType {
  kLuma16Dc = 0, kLuma16Ac = 1, kLuma8x8 = 2, kLuma4x4 = 5
};
int block_type_(int base, int plane)
{
  // Cb: 10 + (base 0 -> 0, 1 -> 1, 2 -> 2, 5 -> 5); Cr: 16 + ...
  return plane == 0 ? base : (plane == 1 ? 10 : 16) + base;
}
const int kMaxPos[22] = {15, 14, 63, 31, 31, 15, 3, 14, 7, 15, 15,
                         14, 63, 31, 31, 15, 15, 14, 63, 31, 31, 15};
const int kC1IsDc[22] = {1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1,
                         0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1};
const int kT2Bcbp[22] = {0, 1, 2, 3, 3, 4, 5, 6, 5, 5, 10,
                         11, 12, 13, 13, 14, 16, 17, 18, 19, 19, 20};
const int kT2Map[22] = {0, 1, 2, 3, 4, 5, 6, 7, 6, 6, 10,
                        11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21};
const int kMaxC2[22] = {4, 4, 4, 4, 4, 4, 3, 4, 3, 3, 4,
                        4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4};
const std::uint8_t kPos2CtxMap8x8[64] = {
    0,  1,  2,  3,  4,  5,  5,  4,  4,  3,  3,  4,  4,  4,  5,  5,
    4,  4,  4,  4,  3,  3,  6,  7,  7,  7,  8,  9,  10, 9,  8,  7,
    7,  6,  11, 12, 13, 11, 6,  7,  8,  9,  14, 10, 9,  8,  6,  11,
    12, 13, 11, 6,  9,  14, 10, 9,  11, 12, 13, 11, 14, 10, 12, 14};
const std::uint8_t kPos2CtxLast8x8[64] = {
    0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4,
    5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8, 8};
bool is8x8_(int type) { return type == 2 || type == 12 || type == 18; }

// ---- the arithmetic decoder (9.3.1.2, 9.3.3.2) ----------------------

struct Ctx { std::uint8_t state = 0, mps = 0; };

struct Cabac {
  Bits* r = nullptr;
  std::uint32_t range = 0, offset = 0;

  void start(Bits* bits)
  {
    r = bits;
    range = 510;
    offset = r->u(9);
  }
  int decision(Ctx& c)
  {
    const std::uint32_t lps = kRangeLps[c.state][(range >> 6) & 3];
    range -= lps;
    int bin;
    if (offset >= range) {
      bin = 1 - c.mps;
      offset -= range;
      range = lps;
      if (c.state == 0) { c.mps = (std::uint8_t)(1 - c.mps); }
      c.state = kNextLps[c.state];
    } else {
      bin = c.mps;
      c.state = kNextMps[c.state];
    }
    while (range < 256) {
      range <<= 1;
      offset = (offset << 1) | (std::uint32_t)r->bit();
    }
    return bin;
  }
  int bypass()
  {
    offset = (offset << 1) | (std::uint32_t)r->bit();
    if (offset >= range) {
      offset -= range;
      return 1;
    }
    return 0;
  }
  int terminate()
  {
    range -= 2;
    if (offset >= range) { return 1; }
    while (range < 256) {
      range <<= 1;
      offset = (offset << 1) | (std::uint32_t)r->bit();
    }
    return 0;
  }
};

void
init_ctx_(Ctx& c, const signed char* mn, int qp)
{
  int pre = ((mn[0] * std::clamp(qp, 0, 51)) >> 4) + mn[1];
  pre = std::clamp(pre, 1, 126);
  if (pre <= 63) {
    c.state = (std::uint8_t)(63 - pre);
    c.mps = 0;
  } else {
    c.state = (std::uint8_t)(pre - 64);
    c.mps = 1;
  }
}

struct Contexts {
  Ctx mb_type[11], transform[3], delta_qp[4], ipr[2], cbp[4];
  Ctx bcbp[22][4], map[22][15], last[22][15], one[22][5], abs[22][5];

  void init(int qp)
  {
    for (int i = 0; i < 11; ++i) { init_ctx_(mb_type[i], kInitMbTypeI[i], qp); }
    for (int i = 0; i < 3; ++i) { init_ctx_(transform[i], kInitTransformI[i], qp); }
    for (int i = 0; i < 4; ++i) { init_ctx_(delta_qp[i], kInitDeltaQpI[i], qp); }
    for (int i = 0; i < 2; ++i) { init_ctx_(ipr[i], kInitIprI[i], qp); }
    for (int i = 0; i < 4; ++i) { init_ctx_(cbp[i], kInitCbpI[i], qp); }
    for (int t = 0; t < 22; ++t) {
      for (int i = 0; i < 4; ++i) { init_ctx_(bcbp[t][i], kInitBcbpI[t][i], qp); }
      for (int i = 0; i < 15; ++i) {
        init_ctx_(map[t][i], kInitMapI[t][i], qp);
        init_ctx_(last[t][i], kInitLastI[t][i], qp);
      }
      for (int i = 0; i < 5; ++i) {
        init_ctx_(one[t][i], kInitOneI[t][i], qp);
        init_ctx_(abs[t][i], kInitAbsI[t][i], qp);
      }
    }
  }
};

// ---- per-macroblock state -------------------------------------------

enum class MbKind : std::uint8_t { kNone, kSkip, kInter, kIntraNxN, kI16 };

struct Mb {
  int slice = -1;
  MbKind kind = MbKind::kNone;
  bool t8x8 = false;
  int cbp = 0;                         // luma, 4 bits
  std::uint8_t tc[3][16] = {};         // CAVLC total coeff per 4x4
  std::uint64_t bits[3] = {};          // CABAC coded flags: 0 DC, 1 + blk
  std::uint64_t bits8[3] = {};         // ... of 8x8 blocks
  int mvx = 0, mvy = 0;                // quarter pixels
  bool intra() const
  {
    return kind == MbKind::kIntraNxN || kind == MbKind::kI16;
  }
};

// The residual of one 4x4 block (dequantized coefficients, raster) as
// the patched IDCT writes it, summed as |pixel - 128|.
int
idct4_sum_(const int d[16])
{
  int t[16];
  for (int i = 0; i < 4; ++i) {   // rows
    const int* x = d + 4 * i;
    const int e = x[0] + x[2], f = x[0] - x[2];
    const int g = (x[1] >> 1) - x[3], h = x[1] + (x[3] >> 1);
    t[4 * i + 0] = e + h;
    t[4 * i + 1] = f + g;
    t[4 * i + 2] = f - g;
    t[4 * i + 3] = e - h;
  }
  int sum = 0;
  for (int j = 0; j < 4; ++j) {   // columns
    const int e = t[j] + t[8 + j], f = t[j] - t[8 + j];
    const int g = (t[4 + j] >> 1) - t[12 + j], h = t[4 + j] + (t[12 + j] >> 1);
    const int r[4] = {e + h, f + g, f - g, e - h};
    for (int k = 0; k < 4; ++k) {
      const int px = std::clamp(128 + ((r[k] + 32) >> 6), 0, 255);
      sum += std::abs(px - 128);
    }
  }
  return sum;
}

int
idct8_sum_(const int d[64])
{
  int t[64];
  auto one = [](const int* x, int s, int* y, int ys) {
    const int a0 = x[0] + x[4 * s], a4 = x[0] - x[4 * s];
    const int a2 = (x[2 * s] >> 1) - x[6 * s];
    const int a6 = x[2 * s] + (x[6 * s] >> 1);
    const int b0 = a0 + a6, b2 = a4 + a2, b4 = a4 - a2, b6 = a0 - a6;
    const int a1 = -x[3 * s] + x[5 * s] - x[7 * s] - (x[7 * s] >> 1);
    const int a3 = x[1 * s] + x[7 * s] - x[3 * s] - (x[3 * s] >> 1);
    const int a5 = -x[1 * s] + x[7 * s] + x[5 * s] + (x[5 * s] >> 1);
    const int a7 = x[3 * s] + x[5 * s] + x[1 * s] + (x[1 * s] >> 1);
    const int b1 = a1 + (a7 >> 2), b7 = a7 - (a1 >> 2);
    const int b3 = a3 + (a5 >> 2), b5 = (a3 >> 2) - a5;
    y[0 * ys] = b0 + b7;
    y[1 * ys] = b2 + b5;
    y[2 * ys] = b4 + b3;
    y[3 * ys] = b6 + b1;
    y[4 * ys] = b6 - b1;
    y[5 * ys] = b4 - b3;
    y[6 * ys] = b2 - b5;
    y[7 * ys] = b0 - b7;
  };
  for (int i = 0; i < 8; ++i) { one(d + 8 * i, 1, t + 8 * i, 1); }
  int col[8];
  int sum = 0;
  for (int j = 0; j < 8; ++j) {
    one(t + j, 8, col, 1);
    for (int k = 0; k < 8; ++k) {
      const int px = std::clamp(128 + ((col[k] + 32) >> 6), 0, 255);
      sum += std::abs(px - 128);
    }
  }
  return sum;
}

int cls4_(int pos) { return (pos / 4 % 2 == 0 && pos % 4 % 2 == 0) ? 0
                            : (pos / 4 % 2 == 1 && pos % 4 % 2 == 1) ? 1 : 2; }
int cls8_(int pos)
{
  const int i = pos / 8, j = pos % 8;
  if (i % 4 == 0 && j % 4 == 0) { return 0; }
  if (i % 2 == 1 && j % 2 == 1) { return 1; }
  if (i % 4 == 2 && j % 4 == 2) { return 2; }
  if ((i % 4 == 0 && j % 2 == 1) || (i % 2 == 1 && j % 4 == 0)) { return 3; }
  if ((i % 4 == 0 && j % 4 == 2) || (i % 4 == 2 && j % 4 == 0)) { return 4; }
  return 5;
}

// blkIdx -> (column, row) in 4x4 units within the macroblock.
int blk_x_(int b) { return (b / 4 % 2) * 2 + b % 2; }
int blk_y_(int b) { return (b / 8) * 2 + (b % 4) / 2; }

// ---- the decoder ----------------------------------------------------

class Reader {
public:
  Reader(int frames, int height, int width, MacroblockSignals* out)
      : _frames(frames), _h(height), _w(width), _out(out)
  {}

  bool run(const std::uint8_t* p, std::size_t n, std::string* err);

private:
  bool fail_(std::string m)
  {
    if (_err.empty()) { _err = std::move(m); }
    return false;
  }
  bool nal_(const std::uint8_t* p, std::size_t n);
  bool sps_(Bits& r);
  bool pps_(Bits& r);
  bool slice_(Bits& r, int nal_type, int nal_ref_idc);
  bool mb_cavlc_(Bits& r, int addr, bool islice);
  bool mb_cabac_(Cabac& c, int addr);
  bool cavlc_block_(Bits& r, int nC, int max, int* levels, int* runs,
                    int* total);
  int nc_(int addr, int plane, int bx, int by) const;
  int cabac_block_(Cabac& c, int addr, int type, int bx, int by,
                   int* coef);
  void luma_residual_(int addr, int qp);
  void predict_mv_(int addr, bool skip, int* mvx, int* mvy) const;
  bool avail_(int addr, int n) const
  {
    return n >= 0 && n < (int)_mbs.size() && _mbs[(std::size_t)n].slice ==
                                                 _mbs[(std::size_t)addr].slice;
  }
  int left_(int a) const { return a % _mw > 0 ? a - 1 : -1; }
  int top_(int a) const { return a >= _mw ? a - _mw : -1; }
  int topright_(int a) const
  {
    return (a >= _mw && a % _mw < _mw - 1) ? a - _mw + 1 : -1;
  }
  int topleft_(int a) const { return (a >= _mw && a % _mw > 0) ? a - _mw - 1 : -1; }

  int _frames, _h, _w, _mw = 0, _mh = 0;
  MacroblockSignals* _out;
  std::string _err;
  std::array<Sps, 32> _sps;
  std::array<Pps, 256> _pps;
  const Sps* _s = nullptr;
  const Pps* _p = nullptr;
  int _frame = -1;           // the picture being read
  int _slice_count = 0;
  std::vector<Mb> _mbs;
  // The macroblock being parsed: its coefficient levels per plane
  // (luma's kept for the residual), dequantized at the end.
  int _qp = 26, _slice_qp = 26;
  int _prev_dqp = 0;         // CABAC: the last macroblock's delta
  int _dc[16];               // I16 luma DC levels, zigzag order
  int _coef4[16][16];        // luma 4x4 levels, zigzag (I16: AC at 1..15)
  int _coef8[4][64];         // luma 8x8 levels, zigzag
  Contexts _ctx;
};

bool
Reader::run(const std::uint8_t* p, std::size_t n, std::string* err)
{
  if (_h % 16 != 0 || _w % 16 != 0 || _frames <= 0) {
    if (err != nullptr) { *err = "codec reader: whole macroblocks needed"; }
    return false;
  }
  _mw = _w / 16;
  _mh = _h / 16;
  _out->frames = _frames;
  _out->mb_h = _mh;
  _out->mb_w = _mw;
  const std::size_t cnt = (std::size_t)_frames * _mh * _mw;
  _out->motion.assign(cnt, 0);
  _out->residual.assign(cnt, 0);
  _out->skip.assign(cnt, 0);
  // Split on start codes (00 00 01, a leading 00 of 00 00 00 01 dropped
  // with the trailing zeros of the NAL before it).
  std::size_t i = 0;
  auto find_start = [&](std::size_t from) -> std::size_t {
    for (std::size_t k = from; k + 2 < n; ++k) {
      if (p[k] == 0 && p[k + 1] == 0 && p[k + 2] == 1) { return k; }
    }
    return n;
  };
  i = find_start(0);
  while (i < n) {
    const std::size_t s = i + 3;
    std::size_t e = find_start(s);
    const std::size_t next = e;
    while (e > s && p[e - 1] == 0) { --e; }
    if (e > s && !nal_(p + s, e - s)) { break; }
    i = next;
  }
  if (_err.empty() && _frame + 1 != _frames) {
    fail_("codec reader: the stream holds " + std::to_string(_frame + 1) +
          " frames, " + std::to_string(_frames) + " expected");
  }
  if (!_err.empty()) {
    if (err != nullptr) { *err = _err; }
    return false;
  }
  return true;
}

bool
Reader::nal_(const std::uint8_t* p, std::size_t n)
{
  const int hdr = p[0];
  const int ref_idc = (hdr >> 5) & 3;
  const int type = hdr & 31;
  if (type != 1 && type != 5 && type != 7 && type != 8) { return true; }
  Bits r;
  r.b.reserve(n);
  int zeros = 0;
  for (std::size_t k = 1; k < n; ++k) {
    if (zeros >= 2 && p[k] == 3) {
      zeros = 0;
      continue;
    }
    r.b.push_back(p[k]);
    zeros = p[k] == 0 ? zeros + 1 : 0;
  }
  if (type == 7) { return sps_(r); }
  if (type == 8) { return pps_(r); }
  return slice_(r, type, ref_idc);
}

bool
Reader::sps_(Bits& r)
{
  Sps s;
  const int profile = (int)r.u(8);
  r.u(16);   // constraint flags, level
  const unsigned id = r.ue();
  if (id >= 32) { return fail_("codec reader: SPS id out of range"); }
  if (profile == 100 || profile == 110 || profile == 122 || profile == 244 ||
      profile == 44 || profile == 83 || profile == 86 || profile == 118 ||
      profile == 128 || profile == 138 || profile == 139 || profile == 134 ||
      profile == 135) {
    s.chroma_format_idc = (int)r.ue();
    if (s.chroma_format_idc == 3 && r.u(1) != 0) {
      return fail_("codec reader: separate colour planes are not read");
    }
    if (r.ue() != 0 || r.ue() != 0) {
      return fail_("codec reader: only 8-bit streams are read");
    }
    if (r.u(1) != 0) {
      return fail_("codec reader: lossless (transform bypass) is not read");
    }
    if (r.u(1) != 0) {   // seq_scaling_matrix_present_flag
      bool nonflat = false;
      const int lists = s.chroma_format_idc != 3 ? 8 : 12;
      for (int k = 0; k < lists; ++k) {
        if (r.u(1) != 0) {
          skip_scaling_list_(r, k < 6 ? 16 : 64, &nonflat);
        }
      }
      return fail_("codec reader: scaling matrices are not read");
    }
  }
  s.log2_max_frame_num = (int)r.ue() + 4;
  s.poc_type = (int)r.ue();
  if (s.poc_type == 0) {
    s.log2_max_poc_lsb = (int)r.ue() + 4;
  } else if (s.poc_type == 1) {
    s.delta_pic_order_always_zero = r.u(1) != 0;
    r.se();
    r.se();
    const unsigned c = r.ue();
    for (unsigned k = 0; k < c && !r.bad; ++k) { r.se(); }
  }
  r.ue();     // max_num_ref_frames
  r.u(1);     // gaps
  s.mb_w = (int)r.ue() + 1;
  s.mb_h = (int)r.ue() + 1;
  s.frame_mbs_only = r.u(1) != 0;
  if (!s.frame_mbs_only) {
    return fail_("codec reader: interlaced streams are not read");
  }
  if (r.bad) { return fail_("codec reader: a truncated SPS"); }
  s.valid = true;
  _sps[id] = s;
  return true;
}

bool
Reader::pps_(Bits& r)
{
  Pps p;
  const unsigned id = r.ue();
  if (id >= 256) { return fail_("codec reader: PPS id out of range"); }
  p.sps_id = (int)r.ue();
  if (p.sps_id >= 32 || !_sps[(std::size_t)p.sps_id].valid) {
    return fail_("codec reader: a PPS before its SPS");
  }
  p.cabac = r.u(1) != 0;
  p.bottom_field_pic_order = r.u(1) != 0;
  if (r.ue() != 0) { return fail_("codec reader: slice groups are not read"); }
  p.num_ref_idx_l0 = (int)r.ue() + 1;
  r.ue();
  p.weighted_pred = r.u(1) != 0;
  r.u(2);
  p.pic_init_qp = 26 + r.se();
  r.se();
  r.se();   // chroma qp offset
  p.deblocking_control = r.u(1) != 0;
  if (r.u(1) != 0) {
    return fail_("codec reader: constrained intra prediction is not read");
  }
  p.redundant_pic_cnt = r.u(1) != 0;
  if (r.more_rbsp_data()) {
    p.transform_8x8 = r.u(1) != 0;
    if (r.u(1) != 0) {
      return fail_("codec reader: scaling matrices are not read");
    }
    r.se();
  }
  if (r.bad) { return fail_("codec reader: a truncated PPS"); }
  p.valid = true;
  _pps[id] = p;
  return true;
}

bool
Reader::slice_(Bits& r, int nal_type, int nal_ref_idc)
{
  const int first_mb = (int)r.ue();
  const int slice_type = (int)(r.ue() % 5);
  const unsigned pid = r.ue();
  if (pid >= 256 || !_pps[pid].valid) {
    return fail_("codec reader: a slice before its PPS");
  }
  _p = &_pps[pid];
  _s = &_sps[(std::size_t)_p->sps_id];
  if (_s->mb_w != _mw || _s->mb_h != _mh) {
    return fail_("codec reader: the stream is " + std::to_string(_s->mb_w * 16) +
                 "x" + std::to_string(_s->mb_h * 16) + ", " +
                 std::to_string(_w) + "x" + std::to_string(_h) + " expected");
  }
  if (slice_type != 0 && slice_type != 2) {
    return fail_("codec reader: only P and I slices are read");
  }
  const bool islice = slice_type == 2;
  if (first_mb == 0) {
    ++_frame;
    if (_frame >= _frames) {
      return fail_("codec reader: the stream holds more than " +
                   std::to_string(_frames) + " frames");
    }
    _mbs.assign((std::size_t)_mw * _mh, Mb{});
    _slice_count = 0;
  }
  if (_frame < 0 || first_mb >= _mw * _mh) {
    return fail_("codec reader: a slice outside any picture");
  }
  const int slice_id = _slice_count++;
  r.u(_s->log2_max_frame_num);   // frame_num
  if (nal_type == 5) { r.ue(); } // idr_pic_id
  if (_s->poc_type == 0) {
    r.u(_s->log2_max_poc_lsb);
    if (_p->bottom_field_pic_order) { r.se(); }
  } else if (_s->poc_type == 1 && !_s->delta_pic_order_always_zero) {
    r.se();
    if (_p->bottom_field_pic_order) { r.se(); }
  }
  if (_p->redundant_pic_cnt) { r.ue(); }
  int nref = _p->num_ref_idx_l0;
  if (!islice) {
    if (r.u(1) != 0) { nref = (int)r.ue() + 1; }
    if (nref != 1) {
      return fail_("codec reader: only one reference picture is read");
    }
    if (r.u(1) != 0) {   // ref_pic_list_modification_flag_l0
      for (;;) {
        const unsigned idc = r.ue();
        if (idc == 3 || r.bad) { break; }
        r.ue();
      }
    }
    if (_p->weighted_pred) {
      return fail_("codec reader: weighted prediction is not read");
    }
  }
  if (nal_ref_idc != 0) {
    if (nal_type == 5) {
      r.u(2);
    } else if (r.u(1) != 0) {
      for (;;) {
        const unsigned op = r.ue();
        if (op == 0 || r.bad) { break; }
        if (op == 1 || op == 3) { r.ue(); }
        if (op == 2) { r.ue(); }
        if (op == 3 || op == 6) { r.ue(); }
        if (op == 4) { r.ue(); }
      }
    }
  }
  if (_p->cabac && !islice) {
    return fail_("codec reader: CABAC P slices are not read");
  }
  _slice_qp = _p->pic_init_qp + r.se();
  if (_p->deblocking_control) {
    if (r.ue() != 1) {
      r.se();
      r.se();
    }
  }
  if (r.bad) { return fail_("codec reader: a truncated slice header"); }
  _qp = _slice_qp;
  _prev_dqp = 0;

  int addr = first_mb;
  if (!_p->cabac) {
    bool more = true;
    while (more) {
      if (!islice) {
        const unsigned run = r.ue();
        for (unsigned k = 0; k < run; ++k) {
          if (addr >= _mw * _mh) {
            return fail_("codec reader: a skip run past the picture");
          }
          Mb& m = _mbs[(std::size_t)addr];
          m.slice = slice_id;
          m.kind = MbKind::kSkip;
          int mvx = 0, mvy = 0;
          predict_mv_(addr, true, &mvx, &mvy);
          m.mvx = mvx;
          m.mvy = mvy;
          const std::size_t o =
              ((std::size_t)_frame * _mh * _mw) + (std::size_t)addr;
          const int dx = mvx / 4, dy = mvy / 4;
          _out->motion[o] = dx * dx + dy * dy;
          _out->skip[o] = 1;
          ++addr;
        }
        if (run > 0 && !r.more_rbsp_data()) { break; }
      }
      if (addr >= _mw * _mh) {
        return fail_("codec reader: a macroblock past the picture");
      }
      if (!mb_cavlc_(r, addr, islice)) { return false; }
      ++addr;
      more = r.more_rbsp_data();
      if (r.bad) { return fail_("codec reader: a truncated slice"); }
    }
  } else {
    while (!r.aligned()) { r.bit(); }
    _ctx.init(_slice_qp);
    Cabac c;
    c.start(&r);
    for (;;) {
      if (addr >= _mw * _mh) {
        return fail_("codec reader: a macroblock past the picture");
      }
      if (!mb_cabac_(c, addr)) { return false; }
      ++addr;
      if (c.terminate() != 0) { break; }
      if (r.bad) { return fail_("codec reader: a truncated slice"); }
    }
  }
  return true;
}

// ---- motion vectors (8.4.1.3) -----------------------------------------

void
Reader::predict_mv_(int addr, bool skip, int* mvx, int* mvy) const
{
  struct N { bool avail; int ref; int x, y; };
  auto get = [&](int n) -> N {
    if (n < 0 || !avail_(addr, n)) { return {false, -1, 0, 0}; }
    const Mb& m = _mbs[(std::size_t)n];
    if (m.intra()) { return {true, -1, 0, 0}; }
    return {true, 0, m.mvx, m.mvy};
  };
  N a = get(left_(addr)), b = get(top_(addr)), c = get(topright_(addr));
  if (!c.avail) { c = get(topleft_(addr)); }
  if (skip) {
    if (!a.avail || !b.avail || (a.ref == 0 && a.x == 0 && a.y == 0) ||
        (b.ref == 0 && b.x == 0 && b.y == 0)) {
      *mvx = 0;
      *mvy = 0;
      return;
    }
  }
  if (!b.avail && !c.avail && a.avail) {
    b = a;
    c = a;
  }
  const int match = (a.ref == 0) + (b.ref == 0) + (c.ref == 0);
  if (match == 1) {
    const N& m = a.ref == 0 ? a : b.ref == 0 ? b : c;
    *mvx = m.x;
    *mvy = m.y;
    return;
  }
  auto med = [](int p, int q, int s) {
    return std::max(std::min(p, q), std::min(std::max(p, q), s));
  };
  *mvx = med(a.x, b.x, c.x);
  *mvy = med(a.y, b.y, c.y);
}

// ---- the luma residual ----------------------------------------------

void
Reader::luma_residual_(int addr, int qp)
{
  const Mb& m = _mbs[(std::size_t)addr];
  const int q6 = qp % 6, qd = qp / 6;
  int sum = 0;
  if (m.kind == MbKind::kI16) {
    // The DC: inverse zigzag, Hadamard, scaled (8.5.10).
    int c[16] = {}, f[16], g[16];
    for (int k = 0; k < 16; ++k) { c[kZigzag4[k]] = _dc[k]; }
    for (int i = 0; i < 4; ++i) {
      const int* x = c + 4 * i;
      const int s0 = x[0] + x[1], s1 = x[0] - x[1];
      const int s2 = x[2] + x[3], s3 = x[2] - x[3];
      f[4 * i + 0] = s0 + s2;
      f[4 * i + 1] = s0 - s2;
      f[4 * i + 2] = s1 - s3;
      f[4 * i + 3] = s1 + s3;
    }
    for (int j = 0; j < 4; ++j) {
      const int s0 = f[j] + f[4 + j], s1 = f[j] - f[4 + j];
      const int s2 = f[8 + j] + f[12 + j], s3 = f[8 + j] - f[12 + j];
      g[j] = s0 + s2;
      g[4 + j] = s0 - s2;
      g[8 + j] = s1 - s3;
      g[12 + j] = s1 + s3;
    }
    const int ls = 16 * kV4[q6][0];
    int dcy[16];
    for (int k = 0; k < 16; ++k) {
      dcy[k] = qp >= 36 ? (g[k] * ls) << (qd - 6)
                        : (g[k] * ls + (1 << (5 - qd))) >> (6 - qd);
    }
    for (int b = 0; b < 16; ++b) {
      const int bx = blk_x_(b), by = blk_y_(b);
      int d[16] = {};
      for (int k = 1; k < 16; ++k) {
        const int pos = kZigzag4[k];
        d[pos] = (_coef4[b][k] * kV4[q6][cls4_(pos)]) << qd;
      }
      d[0] = dcy[by * 4 + bx];
      bool any = false;
      for (int k = 0; k < 16; ++k) { any = any || d[k] != 0; }
      if (any) { sum += idct4_sum_(d); }
    }
  } else if (m.t8x8) {
    for (int b8 = 0; b8 < 4; ++b8) {
      if (((m.cbp >> b8) & 1) == 0) { continue; }
      int d[64] = {};
      bool any = false;
      for (int k = 0; k < 64; ++k) {
        const int lv = _coef8[b8][k];
        if (lv == 0) { continue; }
        any = true;
        const int pos = kZigzag8[k];
        const int ls = 16 * kV8[q6][cls8_(pos)];
        d[pos] = qp >= 36 ? (lv * ls) << (qd - 6)
                          : (lv * ls + (1 << (5 - qd))) >> (6 - qd);
      }
      if (any) { sum += idct8_sum_(d); }
    }
  } else {
    for (int b = 0; b < 16; ++b) {
      if (((m.cbp >> (b / 4)) & 1) == 0) { continue; }
      int d[16] = {};
      bool any = false;
      for (int k = 0; k < 16; ++k) {
        const int lv = _coef4[b][k];
        if (lv == 0) { continue; }
        any = true;
        const int pos = kZigzag4[k];
        d[pos] = (lv * kV4[q6][cls4_(pos)]) << qd;
      }
      if (any) { sum += idct4_sum_(d); }
    }
  }
  const std::size_t o = ((std::size_t)_frame * _mh * _mw) + (std::size_t)addr;
  _out->residual[o] = sum;
}

// ---- CAVLC ------------------------------------------------------------

int
Reader::nc_(int addr, int plane, int bx, int by) const
{
  auto total = [&](int n, int x, int y, bool* ok) -> int {
    if (n < 0 || !avail_(addr, n)) {
      *ok = false;
      return 0;
    }
    *ok = true;
    return _mbs[(std::size_t)n].tc[plane][y * 4 + x];
  };
  bool oka = false, okb = false;
  int na = 0, nb = 0;
  if (bx > 0) {
    oka = true;
    na = _mbs[(std::size_t)addr].tc[plane][by * 4 + bx - 1];
  } else {
    na = total(left_(addr), 3, by, &oka);
  }
  if (by > 0) {
    okb = true;
    nb = _mbs[(std::size_t)addr].tc[plane][(by - 1) * 4 + bx];
  } else {
    nb = total(top_(addr), bx, 3, &okb);
  }
  if (oka && okb) { return (na + nb + 1) >> 1; }
  if (oka) { return na; }
  if (okb) { return nb; }
  return 0;
}

bool
Reader::cavlc_block_(Bits& r, int nC, int max, int* levels, int* runs,
                     int* total)
{
  int tc = 0, t1 = 0;
  if (nC >= 8) {
    const std::uint32_t code = r.u(6);
    t1 = (int)(code & 3);
    tc = (int)(code >> 2);
    if (tc == 0 && t1 == 3) {
      t1 = 0;
    } else {
      ++tc;
    }
  } else {
    const int t = nC < 2 ? 0 : nC < 4 ? 1 : 2;
    bool found = false;
    for (int j = 0; j < 4 && !found; ++j) {
      for (int i = 0; i < 17 && !found; ++i) {
        const int len = kCtLen[t][j][i];
        if (len != 0 && r.peek(len) == kCtCode[t][j][i]) {
          r.pos += (std::size_t)len;
          tc = i;
          t1 = j;
          found = true;
        }
      }
    }
    if (!found) { return fail_("codec reader: a bad coeff_token"); }
  }
  *total = tc;
  for (int k = 0; k < 16; ++k) { levels[k] = 0; runs[k] = 0; }
  if (tc == 0) { return true; }
  if (tc > max) { return fail_("codec reader: too many coefficients"); }
  if (t1 > 0) {
    const std::uint32_t signs = r.u(t1);
    int ntr = t1;
    for (int k = tc - 1; k > tc - 1 - t1; --k) {
      --ntr;
      levels[k] = ((signs >> ntr) & 1) ? -1 : 1;
    }
  }
  static const int kIncVlc[] = {0, 3, 6, 12, 24, 48, 32768};
  int two_or_more = (tc > 3 && t1 == 3) ? 0 : 1;
  int vlc = (tc > 10 && t1 < 3) ? 1 : 0;
  for (int k = tc - 1 - t1; k >= 0; --k) {
    int lev = 0;
    if (vlc == 0) {
      int len = 1;
      while (r.bit() == 0) {
        if (r.bad || ++len > 64) { return fail_("codec reader: a bad level"); }
      }
      if (len < 15) {
        const int sign = (len - 1) & 1;
        lev = ((len - 1) >> 1) + 1;
        lev = sign ? -lev : lev;
      } else if (len == 15) {
        const int code = (int)((1u << 4) | r.u(4));
        const int sign = code & 1;
        lev = ((code >> 1) & 7) + 8;
        lev = sign ? -lev : lev;
      } else {
        const int addbit = len - 16;
        const int offset = (2048 << addbit) - 2032;
        const int n = len - 4;
        const int code = (int)r.u(n);
        lev = (code >> 1) + offset;
        lev = (code & 1) ? -lev : lev;
      }
    } else {
      const int shift = vlc - 1;
      int len = 1;
      while (r.bit() == 0) {
        if (r.bad || ++len > 64) { return fail_("codec reader: a bad level"); }
      }
      int abslev;
      if (len < 16) {
        abslev = ((len - 1) << shift) + 1;
        if (shift) { abslev += (int)r.u(shift); }
      } else {
        const int addbit = len - 5;
        const int offset = (1 << addbit) + (15 << shift) - 2047;
        abslev = (int)r.u(addbit) + offset;
      }
      lev = r.u(1) ? -abslev : abslev;
    }
    if (two_or_more) {
      lev += lev > 0 ? 1 : -1;
      two_or_more = 0;
    }
    levels[k] = lev;
    const int a = std::abs(lev);
    if (a > kIncVlc[vlc]) { ++vlc; }
    if (k == tc - 1 - t1 && a > 3) { vlc = 2; }
  }
  int tz = 0;
  if (tc < max) {
    bool found = false;
    for (int i = 0; i < 16 && !found; ++i) {
      const int len = kTzLen[tc - 1][i];
      if (len != 0 && r.peek(len) == kTzCode[tc - 1][i]) {
        r.pos += (std::size_t)len;
        tz = i;
        found = true;
      }
    }
    if (!found) { return fail_("codec reader: a bad total_zeros"); }
  }
  int left = tz;
  int i = tc - 1;
  if (left > 0 && i > 0) {
    do {
      const int t = std::min(left - 1, 6);
      bool found = false;
      for (int k = 0; k < 16 && !found; ++k) {
        const int len = kRbLen[t][k];
        if (len != 0 && r.peek(len) == kRbCode[t][k]) {
          r.pos += (std::size_t)len;
          runs[i] = k;
          found = true;
        }
      }
      if (!found) { return fail_("codec reader: a bad run_before"); }
      left -= runs[i];
      --i;
    } while (left != 0 && i != 0);
  }
  runs[i] = left;
  return !r.bad || fail_("codec reader: a truncated residual");
}

bool
Reader::mb_cavlc_(Bits& r, int addr, bool islice)
{
  Mb& m = _mbs[(std::size_t)addr];
  m.slice = _slice_count - 1;
  int t = (int)r.ue();
  if (!islice) {
    if (t == 0) {
      m.kind = MbKind::kInter;
    } else if (t < 5) {
      return fail_("codec reader: inter partitions smaller than 16x16 are "
                   "not read");
    } else {
      t -= 5;
    }
  }
  if (m.kind != MbKind::kInter) {
    if (t == 0) {
      m.kind = MbKind::kIntraNxN;
    } else if (t <= 24) {
      m.kind = MbKind::kI16;
    } else {
      return fail_("codec reader: I_PCM is not read");
    }
  }
  const int planes = _s->chroma_format_idc == 3 ? 3 : 1;
  if (_s->chroma_format_idc != 3 && _s->chroma_format_idc != 0) {
    return fail_("codec reader: only 4:4:4 (or monochrome) streams are "
                 "read");
  }
  int i16_cbp = 0;
  if (m.kind == MbKind::kIntraNxN) {
    if (_p->transform_8x8) { m.t8x8 = r.u(1) != 0; }
    const int n = m.t8x8 ? 4 : 16;
    for (int k = 0; k < n; ++k) {
      if (r.u(1) == 0) { r.u(3); }
    }
  } else if (m.kind == MbKind::kI16) {
    i16_cbp = (t - 1) / 12 ? 15 : 0;
    if (((t - 1) / 4) % 3 != 0) {
      return fail_("codec reader: chroma coded block pattern in 4:4:4");
    }
  } else {
    int mvx = 0, mvy = 0;
    predict_mv_(addr, false, &mvx, &mvy);
    m.mvx = mvx + r.se();
    m.mvy = mvy + r.se();
    const std::size_t o =
        ((std::size_t)_frame * _mh * _mw) + (std::size_t)addr;
    const int dx = m.mvx / 4, dy = m.mvy / 4;
    _out->motion[o] = dx * dx + dy * dy;
  }
  if (m.kind != MbKind::kI16) {
    const unsigned code = r.ue();
    if (code > 15) { return fail_("codec reader: a bad coded_block_pattern"); }
    m.cbp = m.kind == MbKind::kInter ? kCbpInterGray[code]
                                     : kCbpIntraGray[code];
    if (m.cbp != 0 && _p->transform_8x8 && m.kind == MbKind::kInter) {
      m.t8x8 = r.u(1) != 0;
    }
  } else {
    m.cbp = i16_cbp;
  }
  std::memset(_coef4, 0, sizeof _coef4);
  std::memset(_coef8, 0, sizeof _coef8);
  std::memset(_dc, 0, sizeof _dc);
  if (m.cbp != 0 || m.kind == MbKind::kI16) {
    _qp = (_qp + r.se() + 52) % 52;
    int lev[16], run[16], tc = 0;
    for (int pl = 0; pl < planes; ++pl) {
      if (m.kind == MbKind::kI16) {
        if (!cavlc_block_(r, nc_(addr, pl, 0, 0), 16, lev, run, &tc)) {
          return false;
        }
        if (pl == 0) {
          int at = -1;
          for (int k = 0; k < tc; ++k) {
            at += run[k] + 1;
            if (at < 16) { _dc[at] = lev[k]; }
          }
        }
      }
      for (int b = 0; b < 16; ++b) {
        const int bx = blk_x_(b), by = blk_y_(b);
        if (((m.cbp >> (b / 4)) & 1) == 0) {
          m.tc[pl][by * 4 + bx] = 0;
          continue;
        }
        const int max = m.kind == MbKind::kI16 ? 15 : 16;
        if (!cavlc_block_(r, nc_(addr, pl, bx, by), max, lev, run, &tc)) {
          return false;
        }
        m.tc[pl][by * 4 + bx] = (std::uint8_t)tc;
        if (pl != 0) { continue; }
        int at = m.kind == MbKind::kI16 ? 0 : -1;
        for (int k = 0; k < tc; ++k) {
          at += run[k] + 1;
          if (at >= 16) { return fail_("codec reader: a run past the block"); }
          if (m.t8x8) {
            _coef8[b / 4][4 * at + b % 4] = lev[k];
          } else {
            _coef4[b][at] = lev[k];
          }
        }
      }
    }
  }
  luma_residual_(addr, _qp);
  return !r.bad || fail_("codec reader: a truncated macroblock");
}

// ---- CABAC (I slices) ------------------------------------------------

int
Reader::cabac_block_(Cabac& c, int addr, int type, int bx, int by,
                     int* coef)
{
  Mb& m = _mbs[(std::size_t)addr];
  const int plane = type >= 16 ? 2 : type >= 10 ? 1 : 0;
  const bool dc = type == 0 || type == 10 || type == 16;
  const bool b8 = is8x8_(type);
  // coded_block_flag from the neighbours' (JM's 4:4:4 rule).
  auto nbit = [&](int n, int nx, int ny) -> int {
    if (n < 0 || !avail_(addr, n)) { return 1; }   // intra: unavailable = 1
    const Mb& o = _mbs[(std::size_t)n];
    if (b8 && !o.t8x8) { return 0; }
    const int bit = dc ? 0 : 1 + 4 * ny + nx;
    const std::uint64_t w = b8 ? o.bits8[plane] : o.bits[plane];
    return (int)((w >> bit) & 1);
  };
  int up, left;
  if (bx > 0) {
    left = nbit(addr, bx - 1, by);
  } else {
    left = nbit(left_(addr), 3, by);
  }
  if (by > 0) {
    up = nbit(addr, bx, by - 1);
  } else {
    up = nbit(top_(addr), bx, 3);
  }
  const int cbf = c.decision(_ctx.bcbp[kT2Bcbp[type]][2 * up + left]);
  const int bit = dc ? 0 : 1 + 4 * by + bx;
  if (cbf == 0) { return 0; }
  if (b8) {
    m.bits[plane] |= (std::uint64_t)0x33 << bit;
    m.bits8[plane] |= (std::uint64_t)0x33 << bit;
  } else {
    m.bits[plane] |= (std::uint64_t)1 << bit;
  }
  // The significance map.
  int sig[64] = {};
  const int i0 = kC1IsDc[type] ? 0 : 1;
  const int i1 = kMaxPos[type] + (kC1IsDc[type] ? 0 : 1);
  Ctx* map = _ctx.map[kT2Map[type]];
  Ctx* last = _ctx.last[kT2Map[type]];
  int count = 0;
  int i = i0;
  bool ended = false;
  for (; i < i1; ++i) {
    const int mc = b8 ? kPos2CtxMap8x8[i] : (i < 15 ? i : 14);
    if (c.decision(map[mc]) != 0) {
      sig[i] = 1;
      ++count;
      const int lc = b8 ? kPos2CtxLast8x8[i] : i;
      if (c.decision(last[lc]) != 0) {
        ended = true;
        break;
      }
    }
  }
  if (!ended) {
    sig[i] = 1;
    ++count;
  }
  // The levels, highest frequency first.
  Ctx* one = _ctx.one[kT2Bcbp[type]];
  Ctx* abs = _ctx.abs[kT2Bcbp[type]];
  int c1 = 1, c2 = 0;
  const int maxc2 = kMaxC2[type];
  const int top = kMaxPos[type] + (kC1IsDc[type] ? 0 : 1);
  for (int k = top; k >= 0; --k) {
    if (sig[k] == 0) { continue; }
    int v = 1 + c.decision(one[c1]);
    if (v == 2) {
      // unary_exp_golomb_level_decode: up to 13 more context bins, then
      // a 0th-order Exp-Golomb suffix.
      int n = 0;
      int bin;
      do {
        bin = c.decision(abs[c2]);
        if (bin) { ++n; }
      } while (bin != 0 && n < 13);
      if (bin != 0 && n == 13) {
        int kk = 0;
        while (c.bypass() != 0) {
          n += 1 << kk;
          if (++kk > 30) { fail_("codec reader: a bad level"); return -1; }
        }
        while (kk-- > 0) { n += c.bypass() << kk; }
      }
      v += n;
      c2 = std::min(c2 + 1, maxc2);
      c1 = 0;
    } else if (c1) {
      c1 = std::min(c1 + 1, 4);
    }
    if (c.bypass() != 0) { v = -v; }
    coef[k] = v;
  }
  return count;
}

bool
Reader::mb_cabac_(Cabac& c, int addr)
{
  Mb& m = _mbs[(std::size_t)addr];
  m.slice = _slice_count - 1;
  if (_s->chroma_format_idc != 3 && _s->chroma_format_idc != 0) {
    return fail_("codec reader: only 4:4:4 (or monochrome) streams are "
                 "read");
  }
  const int planes = _s->chroma_format_idc == 3 ? 3 : 1;
  const int la = left_(addr), ta = top_(addr);
  const Mb* L = (la >= 0 && avail_(addr, la)) ? &_mbs[(std::size_t)la] : nullptr;
  const Mb* T = (ta >= 0 && avail_(addr, ta)) ? &_mbs[(std::size_t)ta] : nullptr;
  // mb_type (I slice).
  const int a = (L != nullptr && L->kind != MbKind::kIntraNxN) ? 1 : 0;
  const int b = (T != nullptr && T->kind != MbKind::kIntraNxN) ? 1 : 0;
  int t = 0;
  if (c.decision(_ctx.mb_type[a + b]) != 0) {
    if (c.terminate() != 0) {
      return fail_("codec reader: I_PCM is not read");
    }
    int s = 1 + 12 * c.decision(_ctx.mb_type[4]);
    if (c.decision(_ctx.mb_type[5]) != 0) {
      s += 4;
      if (c.decision(_ctx.mb_type[6]) != 0) { s += 4; }
    }
    s += 2 * c.decision(_ctx.mb_type[7]);
    s += c.decision(_ctx.mb_type[8]);
    t = s;
  }
  int i16_cbp = 0;
  if (t == 0) {
    m.kind = MbKind::kIntraNxN;
    if (_p->transform_8x8) {
      const int ca = (L != nullptr && L->t8x8) ? 1 : 0;
      const int cb = (T != nullptr && T->t8x8) ? 1 : 0;
      m.t8x8 = c.decision(_ctx.transform[ca + cb]) != 0;
    }
    const int n = m.t8x8 ? 4 : 16;
    for (int k = 0; k < n; ++k) {
      if (c.decision(_ctx.ipr[0]) == 0) {
        c.decision(_ctx.ipr[1]);
        c.decision(_ctx.ipr[1]);
        c.decision(_ctx.ipr[1]);
      }
    }
  } else {
    m.kind = MbKind::kI16;
    i16_cbp = (t - 1) / 12 ? 15 : 0;
    if (((t - 1) / 4) % 3 != 0) {
      return fail_("codec reader: chroma coded block pattern in 4:4:4");
    }
  }
  if (m.kind != MbKind::kI16) {
    int cbp = 0;
    for (int b8 = 0; b8 < 4; ++b8) {
      int ca, cb;
      // A: the 8x8 block to the left; B: above. condTerm 1 when that
      // block's bit is 0 (an unavailable one counts 0).
      if (b8 % 2 == 1) {
        ca = ((cbp >> (b8 - 1)) & 1) ? 0 : 1;
      } else {
        ca = L == nullptr ? 0 : (((L->cbp >> (b8 + 1)) & 1) ? 0 : 1);
      }
      if (b8 >= 2) {
        cb = ((cbp >> (b8 - 2)) & 1) ? 0 : 1;
      } else {
        cb = T == nullptr ? 0 : (((T->cbp >> (b8 + 2)) & 1) ? 0 : 1);
      }
      cbp |= c.decision(_ctx.cbp[ca + 2 * cb]) << b8;
    }
    m.cbp = cbp;
  } else {
    m.cbp = i16_cbp;
  }
  std::memset(_coef4, 0, sizeof _coef4);
  std::memset(_coef8, 0, sizeof _coef8);
  std::memset(_dc, 0, sizeof _dc);
  if (m.cbp != 0 || m.kind == MbKind::kI16) {
    // mb_qp_delta.
    int k = 0;
    if (c.decision(_ctx.delta_qp[_prev_dqp != 0 ? 1 : 0]) != 0) {
      k = 1;
      int ci = 2;
      while (c.decision(_ctx.delta_qp[ci]) != 0) {
        ++k;
        ci = 3;
        if (k > 104) { return fail_("codec reader: a bad mb_qp_delta"); }
      }
    }
    const int dq = (k & 1) ? (k + 1) / 2 : -(k / 2);
    _prev_dqp = dq;
    _qp = (_qp + dq + 52) % 52;
    for (int pl = 0; pl < planes; ++pl) {
      int coef[64];
      if (m.kind == MbKind::kI16) {
        std::memset(coef, 0, sizeof coef);
        if (cabac_block_(c, addr, block_type_(kLuma16Dc, pl), 0, 0, coef) < 0) {
          return false;
        }
        if (pl == 0) {
          for (int q = 0; q < 16; ++q) { _dc[q] = coef[q]; }
        }
      }
      if (m.t8x8) {
        for (int b8 = 0; b8 < 4; ++b8) {
          if (((m.cbp >> b8) & 1) == 0) { continue; }
          std::memset(coef, 0, sizeof coef);
          const int bx = (b8 % 2) * 2, by = (b8 / 2) * 2;
          if (cabac_block_(c, addr, block_type_(kLuma8x8, pl), bx, by,
                           coef) < 0) {
            return false;
          }
          if (pl == 0) {
            std::memcpy(_coef8[b8], coef, sizeof _coef8[b8]);
          }
        }
      } else {
        for (int b = 0; b < 16; ++b) {
          if (((m.cbp >> (b / 4)) & 1) == 0) { continue; }
          std::memset(coef, 0, sizeof coef);
          const int type = block_type_(
              m.kind == MbKind::kI16 ? kLuma16Ac : kLuma4x4, pl);
          if (cabac_block_(c, addr, type, blk_x_(b), blk_y_(b), coef) < 0) {
            return false;
          }
          if (pl == 0) {
            std::memcpy(_coef4[b], coef, sizeof _coef4[b]);
          }
        }
      }
    }
  } else {
    _prev_dqp = 0;
  }
  luma_residual_(addr, _qp);
  return _err.empty();
}

}  // namespace

bool
read_h264(const std::uint8_t* annexb, std::size_t n, int frames, int height,
          int width, MacroblockSignals* out, std::string* err)
{
  if (annexb == nullptr || out == nullptr) {
    if (err != nullptr) { *err = "codec reader: null argument"; }
    return false;
  }
  Reader r(frames, height, width, out);
  return r.run(annexb, n, err);
}

}  // namespace codecopsd
}  // namespace genai
}  // namespace vpipe
