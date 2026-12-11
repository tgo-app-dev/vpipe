#ifndef VPIPE_STAGES_VISION_POSE_RECORD_H
#define VPIPE_STAGES_VISION_POSE_RECORD_H

// THE POSE RECORD: what a pose model's run is, as FlexData, one a picture.
// pose-estimate writes it; skeleton-to-video (and anything downstream)
// reads it through the same code, so the schema lives in one place.
//
//   {format: "vpipe.pose/1",
//    frame_width, frame_height,        the picture the pixels are in
//    skeleton: "goliath",              the layout (pose-skeleton.h)
//    keypoint_count: 308,
//    keypoint_names: [...], links: [[a, b], ...]
//                                      ONLY for a skeleton no built-in
//                                      table knows (a plug-in family's):
//                                      the record then describes itself
//    persons: [{x1, y1, x2, y2,        the box the person was found in
//               box_score, track_id?,  the detector's / tracker's
//               score,                 the keypoints' mean score
//               keypoints: [x, y, score, ...],  keypoint_count triples
//               ...a family's own keys}],
//    ...a family's record-level keys,
//    sideband}                         the picture's, carried
//
// A FAMILY'S OWN DATA rides beside, under keys docs/POSE-ESTIMATE.md
// reserves -- per person keypoints_3d, root_depth, mesh_vertices,
// body_params, camera; per record mesh_faces -- and is carried through a
// read and a write untouched (Person::extra, Record::extra).
//
// LAYOUTS convert BY KEYPOINT NAME (convert()): a keypoint means the
// same thing wherever its name appears, so Goliath's 308 become
// COCO-WholeBody's 133 or DWPose's 134 with the keypoints the source
// lacks at score 0 -- as Sapiens' own Goliath-to-COCO-WholeBody metric
// fills them. Two kinds of name differ only in spelling and are read as
// one: a hand's root is its wrist, and COCO-WholeBody's first joint of a
// finger (`left_thumb1`, `left_forefinger1`) is Goliath's base joint
// (`left_thumb_third_joint`, ...). OpenPose's NECK is made as DWPose
// makes it whenever an OpenPose layout is converted into: the shoulders'
// midpoint, scored 1 where both shoulders score over 0.3 and 0 where not
// -- even from Goliath, whose own `neck` (the base of the throat) sits
// higher than the one ControlNet's pose conditioning was trained on.

#include "common/flex-data.h"
#include "generative-models/pose/pose-skeleton.h"
#include "stages/vision/pose-topdown.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vpipe {
namespace pose {

constexpr const char* kRecordFormat = "vpipe.pose/1";

struct Person {
  Box box;
  float box_score = 1.0f;
  std::int64_t track_id = -1;       // the tracker's, -1: none
  std::vector<Keypoint> keypoints;  // in the picture's pixels
  FlexData extra;                   // a family's own (3-D, a mesh, ...)
};

// A skeleton a record describes itself (keypoint_names + links): the
// storage a Skeleton view of it points into.
struct OwnedSkeleton {
  std::string name;
  std::vector<std::string> names;
  std::vector<genai::pose::SkeletonKeypoint> keypoints;
  std::vector<genai::pose::SkeletonLink> links;
  genai::pose::Skeleton view{};
};

struct Record {
  int frame_width = 0, frame_height = 0;
  // A built-in table, or `owned`'s view.
  const genai::pose::Skeleton* skeleton = nullptr;
  std::shared_ptr<const OwnedSkeleton> owned;
  std::vector<Person> persons;
  FlexData extra;      // record-level keys the schema does not name
  FlexData sideband;
};

// The record as FlexData. A person's `score` is the mean of its
// keypoints' scores.
FlexData to_flex(const Record& r);
// ...and back; false (with why) for what is no pose record.
bool from_flex(const FlexData& d, Record* out, std::string* err);

// A skeleton a record describes itself, from its names and links (each
// keypoint's mirror by its left_ / right_ name, colours white).
std::shared_ptr<const OwnedSkeleton>
make_owned_skeleton(std::string name, std::vector<std::string> names,
                    const std::vector<std::pair<int, int>>& links);

// THE LAYOUTS a record converts into: every built-in skeleton by name
// (goliath, coco_wholebody, coco, openpose, openpose_wholebody).
const genai::pose::Skeleton* layout_named(const std::string& name);
// "goliath, coco_wholebody, ..." for messages.
std::string layout_names();

// `in`'s persons in `to`'s layout, keypoint by keypoint by name (above);
// boxes, scores, track ids and extras carried. The same skeleton: a copy.
Record convert(const Record& in, const genai::pose::Skeleton& to);
// How many of `to`'s keypoints `from` fills (by name, the neck made).
int convert_coverage(const genai::pose::Skeleton& from,
                     const genai::pose::Skeleton& to);

}  // namespace pose
}  // namespace vpipe

#endif
