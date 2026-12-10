#ifndef VPIPE_GENERATIVE_MODELS_VIDU_S3_VIDU_S3_TP_H
#define VPIPE_GENERATIVE_MODELS_VIDU_S3_VIDU_S3_TP_H

// VIDU-S3 ACROSS HOSTS (generative-models/tensor-parallel.h). INTERNAL to
// generative-models/: not installed, not exported.
//
// A rank holds a share of every block's attention HEADS and of its
// feed-forward rows, and runs the whole sequence: q / k / v and fc1 by
// their output rows, the output projection and fc2 by their input
// columns, each of those two a PARTIAL SUM the ranks exchange and add
// before the gated residual (which norms its input: a sum taken after it
// would be another model).
//
// THE SHARE IS IN HEADS; the feed-forward follows them.
//  * Mini's backbone and the refiner (W8A8, groups of 64 / 128): any
//    head boundary h, each feed-forward's at ffn_at(h) -- a multiple of
//    its fc2's input group (10880 = 170 x 64), so the groups are whole on
//    each side.
//    Every int8 code is the unsplit one's and each group's scale too: a
//    rank's partial is the unsplit GEMM's sum over its columns.
//  * Pro's backbone (W4A8 as the release stores it for its FOUR ranks):
//    a share is whole release ranks, heads in multiples of heads / 4 --
//    a COLUMN projection's rank blocks, a ROW projection's input slices
//    (each quantized with its own smoothing, as unsplit) and every
//    expert's slices of those ranks. A DENSE projection (the video's
//    output projection; editing's caption output projection) quantizes
//    its whole input a row at once, so the attention output is GATHERED
//    -- each rank's heads into a zeroed full-width row, the ranks' rows
//    added -- and the projection runs whole on every rank. Editing's
//    dense block-0 feed-forward runs whole too (no exchange).
// Ranks of one share are BIT-IDENTICAL to each other; split against
// unsplit, a partial rounded to bf16 and summed is the one difference.

#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/compute-encoder.h"
#include "apple-silicon/metal-compute/metal-compute.h"
#include "apple-silicon/metal-compute/shared-buffer.h"
#include "generative-models/tensor-parallel.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace vpipe {
namespace genai {

class MetalLlamaWeights;
class GpuFlopsTally;
class TpOverlap;

namespace vidu_s3 {

// A rank's share as the model cuts it. Inactive: the whole model.
// The feed-forward row head boundary `h` of `heads` maps to in a
// feed-forward of `ffn` rows cut at whole `unit`s: ffn / unit x h / heads
// rounded half to even, times `unit`.
int ffn_at(int h, int heads, int ffn, int unit);

struct TpCut {
  bool active = false;
  int rank = 0, ranks = 1;
  int h0 = 0, h1 = 0;   // heads [h0, h1)
  int n_heads = 0;
  int r0 = 0, r1 = 0;   // W4A8: the release's ranks [r0, r1) of 4
  TpShare share;        // as given (its extra's keys)
  int heads() const noexcept { return h1 - h0; }
  int rel() const noexcept { return r1 - r0; }
  // A W8A8 feed-forward of `ffn` rows, its fc2's input group `unit`:
  // this rank's rows [first, end). Inactive: all of them.
  int f_first(int ffn, int unit) const noexcept
  {
    return active ? ffn_at(h0, n_heads, ffn, unit) : 0;
  }
  int f_end(int ffn, int unit) const noexcept
  {
    return active ? ffn_at(h1, n_heads, ffn, unit) : ffn;
  }
};

// The cut of `share` over a model of `heads` heads (`pro`: whole release
// ranks of 4). The share's ffn range is NOT read: every feed-forward
// follows the heads. False, with `err`, where it does not fit (an empty
// share, or a Pro share off the release's ranks).
bool cut_of(const TpShare& share, int heads, bool pro, TpCut* out,
            std::string* err);

// How a rank cuts a W8A8 projection of a block (head dim 128), by its
// role: q|k|v by the output rows of its heads (each head's q | k | v, 384
// rows), the output projection by its heads' input columns, fc1 by the
// [gate | up] rows of its feed-forward share, fc2 by that share's input
// columns. kWhole: all of it.
enum class TpRole : int { kWhole, kQkv, kOut, kFc1, kFc2 };
// A projection's role off its tensors' stem (`..._qkv`, `..._proj`,
// `linear_fc1`, `linear_fc2`); kWhole for anything else.
TpRole tp_role_of(const std::string& stem);
// Output rows (each [first, end), in order) and input columns [c0, c1)
// of an [n, k] projection; `unit` is the feed-forward's fc2 input group
// (fc1 and fc2 alike).
struct TpSlice {
  std::vector<std::pair<int, int>> rows;
  int c0 = 0, c1 = 0;
  int n() const noexcept
  {
    int t = 0;
    for (const auto& [a, b] : rows) { t += b - a; }
    return t;
  }
  int k() const noexcept { return c1 - c0; }
};
TpSlice tp_slice(const TpCut& c, TpRole role, int n, int k, int unit);

// A share's cut names its tensors' cached copies (derived keys), so two
// models over one checkpoint with different shares never share one.
std::string cut_key(const TpCut& c);

// A RANK'S EXCHANGES: one channel a clip (begin / end), every exchange in
// order on every rank. A partial is written into partial(), then reduce()
// commits what is encoded, hands it to the channel, waits for the others'
// sum ON THE CPU -- a GPU parked on an event only a peer's progress sets
// is killed by the watchdog when the peer falls behind -- and adds it
// into y. gather() is the all-gather the dense projections take.
class TpLink {
 public:
  // The add / copy kernels loaded here: valid() says whether they did.
  explicit TpLink(metal_compute::MetalCompute* mc);
  ~TpLink();
  TpLink(const TpLink&) = delete;
  TpLink& operator=(const TpLink&) = delete;

  bool valid() const noexcept { return _add.valid() && _copy.valid(); }
  // `first_seq`: where this generation's exchanges start (the refiner's
  // after the backbone's).
  bool begin(std::shared_ptr<TpChannel> ch, std::function<bool()> stop,
             std::uint64_t first_seq, std::string* err);
  // Every buffer the channel was handed forgotten, the channel let go.
  void end();
  bool open() const noexcept { return _pipe != nullptr; }
  std::uint64_t seq() const noexcept { return _seq; }
  long exchanges() const noexcept { return _exchanges; }

  // The ranks run one checkpoint: where the share asks for it
  // (tp_extra::kCheckpointId), once a generation, its first exchange.
  bool agree(const TpCut& c, const MetalLlamaWeights& src,
             std::string* err);

  // The exchange buffers made ahead at a run's widest -- `reduce` bytes a
  // partial, `gather` a gathered row set (0: no gather) -- so none moves
  // during it: a buffer stays at one address until the channel is told
  // it goes.
  bool reserve(std::size_t reduce, std::size_t gather = 0);
  std::size_t reserved() const noexcept { return _cap; }
  // What reserve() makes: the partial, the others' sum (the wider of the
  // two) and the gather's send row, page-rounded.
  static std::uint64_t bytes_for(std::size_t reduce, std::size_t gather = 0);
  // What its buffers hold now; release() gives them back (each forgotten
  // by the channel first), reserve() or an exchange makes them again.
  std::uint64_t held() const noexcept;
  void release();

  // The partial's buffer (at least `bytes`); null where it cannot grow.
  const metal_compute::SharedBuffer* partial(std::size_t bytes);
  // y[y_off ...] = partial + the others' sum, `count` bf16 elements.
  // `enc` is ended and reopened. False with `err` where the exchange
  // failed (the encoder is open again either way).
  bool reduce(metal_compute::ComputeEncoder& enc,
              metal_compute::CommandStream& cs, GpuFlopsTally& flops,
              const metal_compute::SharedBuffer& y, std::size_t y_off,
              std::size_t count, std::string* err);
  // THE ALL-GATHER: src [rows, local] (bf16, from src_off bytes, row
  // stride src_ld elements) is this rank's columns [col0, col0 + local)
  // of dst [rows, width]; after it dst holds every rank's.
  bool gather(metal_compute::ComputeEncoder& enc,
              metal_compute::CommandStream& cs, GpuFlopsTally& flops,
              const metal_compute::SharedBuffer& src, std::size_t src_off,
              long src_ld, int rows, int local, int col0, int width,
              const metal_compute::SharedBuffer& dst, std::size_t dst_off,
              std::string* err);

 private:
  bool grow_(metal_compute::SharedBuffer& b, std::size_t bytes, bool zero);
  bool exchange_(metal_compute::ComputeEncoder& enc,
                 metal_compute::CommandStream& cs, GpuFlopsTally& flops,
                 int lane, const metal_compute::SharedBuffer& part,
                 std::size_t bytes, std::string* err);
  void add_(metal_compute::ComputeEncoder& enc,
            const metal_compute::SharedBuffer& a,
            const metal_compute::SharedBuffer& b,
            const metal_compute::SharedBuffer& y, std::size_t y_off,
            std::size_t count);

  metal_compute::MetalCompute* _mc = nullptr;
  std::shared_ptr<TpChannel> _ch;
  std::unique_ptr<TpOverlap> _pipe;
  metal_compute::ComputeLibrary _lib;
  metal_compute::ComputeFunction _add, _copy;
  // lane 0: the partial and the others' sum; lane 1: the gather's row.
  metal_compute::SharedBuffer _part, _recv, _send;
  std::size_t _cap = 0;
  std::uint64_t _seq = 0;
  long _exchanges = 0;
  bool _agreed = false;
  std::uint64_t _ckpt = 0;
};

}  // namespace vidu_s3
}  // namespace genai
}  // namespace vpipe

#endif
