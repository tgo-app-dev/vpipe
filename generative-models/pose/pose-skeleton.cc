#include "generative-models/pose/pose-skeleton.h"

namespace vpipe {
namespace genai {
namespace pose {

namespace {

using Keypoint = SkeletonKeypoint;
using Link = SkeletonLink;

#include "generative-models/pose/pose-skeletons.inc"
#include "generative-models/pose/openpose-skeletons.inc"

template <std::size_t K, std::size_t L>
constexpr Skeleton
make_(const char* name, const Keypoint (&k)[K], const Link (&l)[L])
{
  return Skeleton{name, (int)K, k, (int)L, l};
}

const Skeleton kSkeletons[] = {
    make_("goliath", goliath_kpts, goliath_links),
    make_("coco_wholebody", coco_wholebody_kpts, coco_wholebody_links),
    make_("coco", coco_kpts, coco_links),
    make_("openpose", openpose_kpts, openpose_links),
    make_("openpose_wholebody", openpose_wholebody_kpts,
          openpose_wholebody_links),
};

}  // namespace

const Skeleton*
skeleton_for(int keypoints) noexcept
{
  for (const Skeleton& s : kSkeletons) {
    if (s.count == keypoints) { return &s; }
  }
  return nullptr;
}

const Skeleton*
skeleton_named(const std::string& name) noexcept
{
  for (const Skeleton& s : kSkeletons) {
    if (name == s.name) { return &s; }
  }
  return nullptr;
}

const std::vector<const Skeleton*>&
skeletons()
{
  static const std::vector<const Skeleton*> all = [] {
    std::vector<const Skeleton*> v;
    for (const Skeleton& s : kSkeletons) { v.push_back(&s); }
    return v;
  }();
  return all;
}

std::vector<int>
flip_index(const Skeleton& s)
{
  std::vector<int> f((std::size_t)s.count);
  for (int i = 0; i < s.count; ++i) {
    f[(std::size_t)i] = s.keypoints[i].flip;
  }
  return f;
}

}  // namespace pose
}  // namespace genai
}  // namespace vpipe
