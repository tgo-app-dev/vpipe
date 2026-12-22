#ifndef VPIPE_STAGES_VISION_REID_GALLERY_H
#define VPIPE_STAGES_VISION_REID_GALLERY_H

// THE IDENTITY GALLERY person-reid keeps: who has been seen, as a few
// appearance features each, so a person who leaves and comes back -- or
// whom the tracker loses behind someone -- is given the id they had.
//
// A TRACKER AND RE-IDENTIFICATION DO DIFFERENT JOBS, and the gallery
// takes the tracker's answer where it has one. byte-track links boxes
// frame to frame by motion and overlap: reliable while a person stays in
// view, lost the moment they are hidden or leave, after which they come
// back as a NEW track id. So:
//
//   * a box whose track id the gallery has already named keeps that
//     identity (`trust_tracks`) -- UNLESS its crop is good enough to judge
//     (Observation::may_update) and looks nothing like the identity (its
//     best cosine under `switch_threshold`): a tracker links boxes by
//     overlap, so a cut, or one person stepping into another's place,
//     carries a track over to someone else (MEASURED: byte-track kept one
//     track through two hard cuts between two people; the second scored
//     0.05 against the first's bank). The link is then BROKEN and the box
//     matched as a stranger;
//   * a box of a new track id, or with none (no tracker upstream), is
//     matched by appearance against the identities NOT already present in
//     this frame -- all such boxes at once, one identity at most each
//     (the Hungarian assignment on 1 - cosine), a pair below
//     `match_threshold` not matched;
//   * a box still unmatched becomes a NEW identity -- if its crop is good
//     enough to remember (Observation::may_update; person-reid decides it
//     from the box's size, its overlap with another person's box and,
//     with a pose record, whether the torso's keypoints are visible).
//     Otherwise it is left unnamed and asked again next frame.
//
// An identity remembers up to `bank_size` features (its BANK), a feature
// joining only when it is new -- its best cosine to the bank under
// `bank_novelty` -- so the bank spans the person's views (front, back,
// side) rather than repeating one; when full the oldest leaves. An
// identity's similarity to a box is its bank's BEST cosine.
//
// Features are L2-normalized, so a dot product is the cosine.

#include "common/flex-data.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <iosfwd>
#include <vector>

namespace vpipe {
namespace reid {

struct GalleryOptions {
  // A box's appearance names an identity at this cosine or more.
  float match_threshold = 0.5f;
  // An identity's features at most.
  int bank_size = 16;
  // A feature joins the bank when its best cosine to it is under this.
  float bank_novelty = 0.95f;
  // At most this many identities; past it the longest unseen leaves.
  int max_identities = 1024;
  // An identity unseen for this many frames is forgotten (0: never).
  int forget_after = 0;
  // A track id's identity is remembered this many frames after the track
  // was last seen (a tracker that revives a lost track keeps its id).
  int track_memory = 300;
  // A known track keeps its identity without its appearance being asked.
  bool trust_tracks = true;
  // ...unless a crop good enough to judge scores under this against it.
  float switch_threshold = 0.3f;
};

struct Observation {
  const float* feat = nullptr;   // dim floats, L2-normalized
  std::int64_t track_id = -1;    // the tracker's (-1: none)
  // Its crop is good enough to remember (a new identity, a bank entry).
  bool may_update = true;
};

struct Assignment {
  std::int64_t person_id = -1;   // -1: none (not good enough to remember)
  float similarity = 0.0f;       // its best cosine to the identity's bank
  bool is_new = false;           // the identity was made for it
  bool by_track = false;         // kept by its track id
  bool track_broken = false;     // its track was someone else's until now
  std::string name;              // the identity's name, where it has one
};

class Gallery {
 public:
  Gallery(int dim, GalleryOptions opt);

  int dim() const noexcept { return _dim; }
  const GalleryOptions& options() const noexcept { return _opt; }

  // One frame's boxes: an identity each (see above).
  std::vector<Assignment> assign(const std::vector<Observation>& obs);

  std::size_t size() const noexcept { return _ids.size(); }
  std::int64_t frames() const noexcept { return _frame; }
  // An identity's bank, for tests ([] where there is none).
  std::vector<std::vector<float>> bank(std::int64_t id) const;
  // Its best cosine to `feat`, -2 where there is no such identity.
  float similarity(std::int64_t id, const float* feat) const;
  void clear();

  // The gallery as FlexData, and back: {format: "vpipe.reid-gallery/1",
  // dim, next_id, identities: [{id, name?, seen, bank: ["<base64 of D
  // float32s, little-endian>", ...]}]}. from_flex also reads a bank entry
  // written as D numbers, and keeps the LAST max_identities of a longer
  // file. A name typed into a saved gallery is carried on that identity's
  // boxes (person_name). Reading one starts the frame count over; the
  // track ids are a run's and are not kept.
  FlexData to_flex() const;
  bool from_flex(const FlexData& d, std::string* err);
  // to_flex()'s text, written an identity at a time.
  bool write_json(std::ostream& out) const;
  // The most a gallery of these options holds on the host.
  static std::uint64_t bytes_for(int dim, const GalleryOptions& opt);

 private:
  struct Identity {
    std::int64_t id = 0;
    std::string name;
    std::int64_t last_seen = 0;
    std::uint64_t seen = 0;          // frames it was named in
    std::vector<std::vector<float>> bank;
  };
  FlexData identity_flex_(const Identity& who) const;
  struct TrackEntry {
    std::int64_t person_id = 0;
    std::int64_t last_seen = 0;
  };

  float best_(const Identity& who, const float* f) const;
  void remember_(Identity& who, const float* f);
  Identity* find_(std::int64_t id);
  void forget_();

  int _dim;
  GalleryOptions _opt;
  std::vector<Identity> _ids;
  std::unordered_map<std::int64_t, TrackEntry> _tracks;
  std::int64_t _next_id = 1;
  std::int64_t _frame = 0;
};

// The assignment of rows to columns minimizing the summed cost, at most
// one each way (a rectangular cost [rows, cols], row-major); a pair whose
// cost is `forbid` or more is never made. out[r] = the column, or -1.
std::vector<int> hungarian(const std::vector<float>& cost, int rows,
                           int cols, float forbid);

}  // namespace reid
}  // namespace vpipe

#endif
