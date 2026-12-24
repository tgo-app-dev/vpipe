#ifndef VPIPE_GENERATIVE_MODELS_SEEDVR2_SEEDVR2_WINDOWS_H
#define VPIPE_GENERATIVE_MODELS_SEEDVR2_SEEDVR2_WINDOWS_H

// The window rules of SeedVR2's NaDiT (ComfyUI's comfy/ldm/seedvr/
// model.py make_720Pwindows_bysize / make_shifted_720Pwindows_bysize; the
// release's dit_v2/window.py), restated exactly -- Python's round (half to
// even), ceil and int (toward zero) -- and the packed layout one layer's
// attention reads: every window a SEGMENT of its video tokens then the
// whole text, padded to a whole number of tiles.

#include <cstdint>
#include <vector>

namespace vpipe {
namespace genai {
namespace seedvr2 {

// One window of a (t, h, w) token grid: [t0, t1) x [h0, h1) x [w0, w1).
struct Window {
  int t0, t1, h0, h1, w0, w1;
  int tokens() const noexcept { return (t1 - t0) * (h1 - h0) * (w1 - w0); }
};

// The windows of a grid in the reference's order (columns outermost, then
// rows, then time). num (4, 3, 3) is every checkpoint's; the area is
// scaled to the 45 x 80 token reference.
std::vector<Window> plain_windows(int t, int h, int w, int nt = 4,
                                  int nh = 3, int nw = 3);
std::vector<Window> shifted_windows(int t, int h, int w, int nt = 4,
                                    int nh = 3, int nw = 3);

// One layer kind's packed sequence.
struct Packed {
  int rows = 0;               // whole segments, a multiple of `align`
  int nwin = 0;
  std::vector<int> meta;      // [rows] source: token, -1 - l, INT_MIN
  std::vector<float> pos;     // [rows, 4] rotary positions (t, h, w, 0)
  std::vector<int> row_of;    // [tokens] the packed row of each token
  std::vector<int> seg0;      // [nwin] each window's first TEXT row
  std::vector<int> seg_start; // [nwin + 1] segment boundaries
  std::vector<std::uint16_t> mask;  // [rows] bf16: 0 a key, -1e30 padding
  // The real (query, key) pairs a head computes: sum over windows of
  // (tokens + text)^2.
  long long pairs = 0;
};

// `pixel`: the 7B's rotary positions (linspace(-1, 1) over the window's
// extent on each axis; the text carries none); else the 3B's (integer,
// the time offset by `text_len`, the text (l, l, l)).
Packed pack(const std::vector<Window>& wins, int t, int h, int w,
            int text_len, bool pixel, int align);

// The block-sparse attention's lists for one packed sequence: query block
// i (bq rows) visits the key blocks (bk rows) of its own segment.
void spans(const Packed& p, int bq, int bk, std::vector<int>* qb_off,
           std::vector<int>* qb_blocks);

// torch.linspace(-1, 1, n)[i] as torch computes it in float32: the
// two-sided formula (start + i * step for the first half, end - (n - 1 -
// i) * step for the rest).
float linspace_m11(int n, int i);

}  // namespace seedvr2
}  // namespace genai
}  // namespace vpipe

#endif
