#ifndef VPIPE_STAGES_IMAGE_PICTURES_H
#define VPIPE_STAGES_IMAGE_PICTURES_H

// THE PICTURES ONE GENERATION MAKES, for generate-image's family loops:
// one, or a PARALLEL BATCH (`batch_mode: parallel`) stepped together --
// step i of picture 0, 1, ..., N-1, then step i + 1 -- so every
// picture's live preview moves on at the same rate and any one of them
// can be stopped while the others go on.
//
// WHAT IS PER PICTURE AND WHAT IS SHARED. Each picture owns its noise
// (its seed), its sampler state, its x0 tap and its latent; the DiT,
// the conditioning, the references and every cache derived from them
// alone (FLUX.2's reference K/V, Qwen-Image-2.1's prefix K/V, Fibo
// 2.0's text pass) are the generation's. A picture's step runs exactly
// the forwards a generation of its own would run, in the same order
// within it, so a picture of a parallel batch is the generation its
// seed would have made alone -- what the parallel batch test holds
// byte for byte. Nothing batches ROWS across pictures: each forward is
// one picture's.
//
// Host-only, not installed.

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace vpipe {

struct ImagePictures {
  // One a picture, in output order.
  std::vector<std::uint64_t> seeds;
  // Whether picture b goes on, asked before each of its steps. Unset:
  // every picture does.
  std::function<bool(int)> live;
  // Picture b's latent after each of its steps, in the family's output
  // layout (generate-image's step_latent port). Unset: nobody listens.
  std::function<void(int, const std::vector<float>&)> emit_step;
  // At the top of each step: (step, steps), from 1. Unset: nothing.
  std::function<void(int, int)> at_step;
  // The right-hand text of the denoise bar: a batch's place ("picture 2
  // of 4", "4 pictures"). Empty for a picture of its own.
  std::string progress_detail;

  int count() const noexcept { return (int)seeds.size(); }
  bool alive(int b) const { return !live || live(b); }

  // Steps [start, end) of every live picture: each step's pictures in
  // order, then the next step. `one(b, i)` runs picture b's step i and
  // returns false to end the generation -- a fault, or the pipeline
  // stopping -- which makes this false. `step_done(i)` follows the last
  // picture's step i. A picture stopped mid-way is passed over from its
  // next step on; one whose step has begun finishes it.
  template <class One, class Done>
  bool
  step(int start, int end, One&& one, Done&& step_done) const
  {
    for (int i = start; i < end; ++i) {
      if (at_step) { at_step(i - start + 1, end - start); }
      for (int b = 0; b < count(); ++b) {
        if (!alive(b)) { continue; }
        if (!one(b, i)) { return false; }
      }
      step_done(i);
    }
    return true;
  }

  // What the loop hands back: `unpack(xs[b])` for each picture still
  // live, an EMPTY latent for one stopped on the way -- which the stage
  // sends on as an all-zero picture.
  template <class State, class Unpack>
  std::vector<std::vector<float>>
  results(const std::vector<State>& xs, Unpack&& unpack) const
  {
    std::vector<std::vector<float>> out((std::size_t)count());
    for (int b = 0; b < count() && b < (int)xs.size(); ++b) {
      if (alive(b)) { out[(std::size_t)b] = unpack(xs[(std::size_t)b]); }
    }
    return out;
  }
};

}  // namespace vpipe

#endif
