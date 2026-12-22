#ifndef VPIPE_STAGES_VISION_PERSON_REID_STAGE_H
#define VPIPE_STAGES_VISION_PERSON_REID_STAGE_H

#include "common/flex-data.h"
#include "common/job.h"
#include "pipeline/memory-plan.h"
#include "pipeline/resource-plan.h"
#include "pipeline/runtime-context.h"
#include "pipeline/typed-stage.h"
#include "stages/vision/reid-family.h"
#include "stages/vision/reid-gallery.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vpipe {

// PERSON RE-IDENTIFICATION: a picture and the persons in it (their boxes)
// in, each person's appearance feature and a PERSISTENT IDENTITY out --
// the same id for the same person when they leave and come back, are
// hidden for a while, or are given a new track id by the tracker. The
// stage is the TASK's; the model is a family's (stages/vision/
// reid-family.h), chosen by `hf_dir`: PersonViT (lakeAGI/PersonViTReID,
// ViT-S / ViT-B, MSMT17 / Market-1501 / DukeMTMC / Occluded-Duke). The
// identities are the stage's gallery (stages/vision/reid-gallery.h).
//
// WHERE IT SITS. Its boxes are a detector's or a tracker's record, or a
// pose record -- and it hands the same record on, each person gaining
// `person_id`, so the stages around it keep working:
//
//   yolo-detection -> byte-track -> person-reid -> pose-estimate
//     the tracker links frames; re-identification names the tracks,
//     stitches a track that broke, and breaks one the tracker carried
//     over to someone else (a cut, a crossing); pose-estimate carries
//     person_id (and any other key of a box) onto its persons.
//   yolo-detection -> byte-track -> pose-estimate -> person-reid
//     re-identification reads the pose record, and uses each person's
//     keypoints to judge the crop: a person whose torso is not visible
//     (shoulders and hips) is matched but not REMEMBERED -- an occluded
//     crop would teach the gallery someone else's appearance.
//   yolo-detection -> person-reid
//     no tracker: every box is matched by appearance alone, a frame's
//     boxes at once, one identity each.
//
//   iport0  image     planar RGB [3, H, W] (RGBA [4, H, W]: its colour
//                     planes), u8, or f16 / f32 in [0, 1]
//   iport1  boxes     OPTIONAL, one record a picture: yolo-detection's or
//                     byte-track's {frame_width, frame_height, detections:
//                     [{class_id, class_name, score, x1, y1, x2, y2,
//                     track_id?}]} -- its persons (class_name "person",
//                     else class_id `person_class`) of score >=
//                     min_box_score -- or pose-estimate's vpipe.pose/1
//                     record (every person). Unwired: the whole picture is
//                     one person (a gallery of person crops)
//   oport0  persons   the boxes record as it came (unwired: a detection
//                     record of the picture), each person read gaining
//                     person_id (when named), reid_similarity,
//                     new_person (true the frame its identity was made),
//                     track_switch (its track id was someone else's until
//                     this frame: the tracker's link broken),
//                     person_name (a gallery's named identity) and
//                     embedding (emit_embeddings)
//   oport1  embeddings  f32 [N, D]: the persons' features in the record's
//                     order, sideband person_ids / track_ids
//   oport2  overlay   u8 [3, H, W]: the picture with each person's box in
//                     its identity's colour and its id
class PersonReidStage final : public TypedStage<PersonReidStage> {
public:
  static constexpr const char* kTypeName = "person-reid";

  PersonReidStage(const SessionContextIntf* session, std::string id,
                  std::vector<InEdge> iports, FlexData config);
  ~PersonReidStage() override;

  Job initialize(RuntimeContext& ctx) override;
  Job process(RuntimeContext& ctx) override;
  void reset_run_state() override;

  std::vector<ResourceClaim> declare_resources() const override;
  StageMemory declare_memory() const override;

  const StageSpec& spec() const noexcept override;

  // Test-only.
  int loads() const noexcept { return _loads; }
  std::uint64_t emitted() const noexcept { return _emitted; }
  std::uint64_t scratch_stated() const noexcept { return _scratch_stated; }
  // Identities at the end of the last stream (the gallery is let go).
  std::size_t identities() const noexcept { return _identities; }
  float match_threshold() const noexcept { return _threshold; }
  // What a picture of h x w with `persons` persons holds beside the
  // weights: the model's run, the packed picture, the overlay, each
  // person's feature three times over (the model's output, the record's
  // `embedding`, the embeddings beat), the gallery at its cap and, until
  // read, the gallery file's parse.
  std::uint64_t run_bytes(int h, int w, int persons) const;
  std::uint64_t run_bytes(int h, int w) const
  {
    return run_bytes(h, w, kPlanPersons);
  }
  static constexpr int kPlanPersons = 64;

  // One person of a boxes record, as the stage reads it (public for
  // tests).
  struct Candidate {
    std::size_t index = 0;          // in the record's array
    reid::Box box;                  // in the picture's pixels
    float score = 1.0f;
    std::int64_t track_id = -1;
    bool torso = true;              // visible, or no keypoints to say
    bool keypoints = false;         // the record carried them
  };
  // The persons of a record (or the whole picture where `rec` is null),
  // scaled onto a w x h picture; `key` the array they are in
  // ("detections", "persons", or "" for none).
  std::vector<Candidate> candidates(const FlexData& rec, int w, int h,
                                    std::string* key) const;
  // Whether each candidate's crop is good enough to remember: its box
  // tall enough, scored high enough, not covered by another's, its torso
  // visible.
  std::vector<bool> rememberable(const std::vector<Candidate>& c) const;

private:
  std::string path_() const;
  std::string scratch_label_() const;
  reid::Options options_() const;
  bool plan_(reid::Plan* out, std::string* err) const;
  bool load_();
  void release_();
  void revise_scratch_(int h, int w, int persons);
  bool fits_(int h, int w, int persons, std::string* why);
  bool ensure_gallery_();
  void save_gallery_();

  std::string _hf_dir;
  bool _bnneck = true;
  bool _flip_test = false;
  int _batch = 16;
  double _min_box_score = 0.3;
  int _person_class = 0;
  int _max_persons = 0;
  double _threshold_asked = 0.0;   // 0: the family's default
  double _switch_asked = 0.0;      // 0: 0.6 x the threshold
  float _threshold = 0.5f;
  reid::GalleryOptions _gopt;
  double _min_box_height = 64.0;
  double _update_min_score = 0.5;
  double _max_overlap = 0.5;
  bool _require_torso = true;
  double _min_kpt_score = 0.3;
  bool _emit_embeddings = true;
  std::string _gallery_path;
  int _thickness = 0;
  int _i8_tier = -1;
  bool _autotune = true;

  const reid::Family* _family = nullptr;
  std::unique_ptr<reid::Runner> _runner;
  std::unique_ptr<reid::Gallery> _gallery;
  std::size_t _identities = 0;
  std::vector<std::uint8_t> _packed;   // a picture read row by row
  std::vector<std::string> _held;
  int _loads = 0;
  std::uint64_t _emitted = 0;
  double _run_s = 0.0;
  std::uint64_t _run_persons = 0, _run_flops0 = 0;
  void report_run_();
  std::uint64_t _scratch_stated = 0;
  int _stated_h = 0, _stated_w = 0, _stated_persons = 0;
  bool _warned_shape = false, _warned_boxes = false;
};

}  // namespace vpipe

#endif
