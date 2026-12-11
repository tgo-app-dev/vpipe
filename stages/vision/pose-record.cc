#include "stages/vision/pose-record.h"

#include <algorithm>
#include <cstring>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace vpipe {
namespace pose {

namespace sk = genai::pose;

namespace {

// The keys the schema names; every other key is a family's, carried.
constexpr std::string_view kRecordKeys[] = {
    "format", "frame_width", "frame_height", "skeleton", "keypoint_count",
    "keypoint_names", "links", "persons", "sideband"};
constexpr std::string_view kPersonKeys[] = {
    "x1", "y1", "x2", "y2", "box_score", "track_id", "score", "keypoints"};

template <std::size_t N>
bool
named_(const std::string_view (&keys)[N], std::string_view k)
{
  for (std::string_view s : keys) {
    if (s == k) { return true; }
  }
  return false;
}

bool
starts_(std::string_view s, std::string_view p)
{
  return s.size() >= p.size() && s.substr(0, p.size()) == p;
}

bool
ends_(std::string_view s, std::string_view p)
{
  return s.size() >= p.size() && s.substr(s.size() - p.size()) == p;
}

// The one spelling of two that name the same keypoint: a hand's root is
// its wrist; COCO-WholeBody's first joint of a finger is Goliath's
// "third joint" (its joints count 4 at the tip down to the third joint at
// the knuckle, COCO-WholeBody's 4 down to 1).
std::string
canon_(std::string_view n)
{
  std::string s(n);
  if (ends_(s, "_hand_root")) {
    return s.substr(0, s.size() - 10) + "_wrist";
  }
  static constexpr std::string_view kFingers[] = {
      "_thumb", "_forefinger", "_middle_finger", "_ring_finger",
      "_pinky_finger"};
  for (std::string_view f : kFingers) {
    const std::string one = std::string(f) + "1";
    if (ends_(s, one) && (starts_(s, "left") || starts_(s, "right"))) {
      return s.substr(0, s.size() - 1) + "_third_joint";
    }
  }
  return s;
}

std::string
mirror_(std::string_view n)
{
  if (starts_(n, "left_")) { return "right_" + std::string(n.substr(5)); }
  if (starts_(n, "right_")) { return "left_" + std::string(n.substr(6)); }
  return std::string(n);
}

bool
openpose_(const sk::Skeleton& s)
{
  return starts_(s.name, "openpose");
}

int
index_of_(const sk::Skeleton& s, std::string_view name)
{
  for (int i = 0; i < s.count; ++i) {
    if (name == s.keypoints[i].name) { return i; }
  }
  return -1;
}

}  // namespace

std::shared_ptr<const OwnedSkeleton>
make_owned_skeleton(std::string name, std::vector<std::string> names,
                    const std::vector<std::pair<int, int>>& links)
{
  auto o = std::make_shared<OwnedSkeleton>();
  o->name = std::move(name);
  o->names = std::move(names);
  const int n = (int)o->names.size();
  std::unordered_map<std::string, int> at;
  for (int i = 0; i < n; ++i) { at.emplace(o->names[(std::size_t)i], i); }
  o->keypoints.resize((std::size_t)n);
  for (int i = 0; i < n; ++i) {
    auto& k = o->keypoints[(std::size_t)i];
    k.name = o->names[(std::size_t)i].c_str();
    const auto it = at.find(mirror_(o->names[(std::size_t)i]));
    k.flip = it == at.end() ? i : it->second;
    k.color[0] = k.color[1] = k.color[2] = 255;
  }
  for (const auto& [a, b] : links) {
    if (a < 0 || b < 0 || a >= n || b >= n) { continue; }
    o->links.push_back(sk::SkeletonLink{a, b, {255, 255, 255}});
  }
  o->view = sk::Skeleton{o->name.c_str(), n, o->keypoints.data(),
                         (int)o->links.size(), o->links.data()};
  return o;
}

FlexData
to_flex(const Record& r)
{
  FlexData out = FlexData::make_object();
  auto root = out.as_object();
  const sk::Skeleton* s = r.skeleton;
  root.insert("format", FlexData::make_string(kRecordFormat));
  root.insert("frame_width", FlexData::make_int(r.frame_width));
  root.insert("frame_height", FlexData::make_int(r.frame_height));
  root.insert("skeleton", FlexData::make_string(s ? s->name : ""));
  root.insert("keypoint_count", FlexData::make_int(s ? s->count : 0));
  if (s != nullptr && sk::skeleton_named(s->name) != s) {
    // A skeleton no built-in table knows describes itself.
    FlexData names = FlexData::make_array();
    auto na = names.as_array();
    for (int i = 0; i < s->count; ++i) {
      na.push_back(std::string_view(s->keypoints[i].name));
    }
    root.insert("keypoint_names", std::move(names));
    FlexData links = FlexData::make_array();
    auto la = links.as_array();
    for (int l = 0; l < s->links; ++l) {
      FlexData p = FlexData::make_array();
      p.as_array().push_back((std::int64_t)s->link[l].a);
      p.as_array().push_back((std::int64_t)s->link[l].b);
      la.push_back(std::move(p));
    }
    root.insert("links", std::move(links));
  }
  FlexData arr = FlexData::make_array();
  auto av = arr.as_array();
  for (const Person& pp : r.persons) {
    FlexData e = FlexData::make_object();
    auto eo = e.as_object();
    eo.insert("x1", FlexData::make_real(pp.box.x1));
    eo.insert("y1", FlexData::make_real(pp.box.y1));
    eo.insert("x2", FlexData::make_real(pp.box.x2));
    eo.insert("y2", FlexData::make_real(pp.box.y2));
    eo.insert("box_score", FlexData::make_real(pp.box_score));
    if (pp.track_id >= 0) {
      eo.insert("track_id", FlexData::make_int(pp.track_id));
    }
    double sum = 0.0;
    FlexData kp = FlexData::make_array();
    auto ka = kp.as_array();
    ka.reserve(pp.keypoints.size() * 3);
    for (const Keypoint& q : pp.keypoints) {
      ka.push_back((double)q.x);
      ka.push_back((double)q.y);
      ka.push_back((double)q.score);
      sum += q.score;
    }
    eo.insert("score",
              FlexData::make_real(pp.keypoints.empty()
                                      ? 0.0
                                      : sum / (double)pp.keypoints.size()));
    eo.insert("keypoints", std::move(kp));
    // A family's own (3-D keypoints, a mesh), written through; never
    // over a schema key.
    if (pp.extra.is_object()) {
      for (const auto& [key, v] : pp.extra.as_object()) {
        if (!named_(kPersonKeys, key)) { eo.insert_or_assign(key, v); }
      }
    }
    av.push_back(std::move(e));
  }
  root.insert("persons", std::move(arr));
  if (r.extra.is_object()) {
    for (const auto& [key, v] : r.extra.as_object()) {
      if (!named_(kRecordKeys, key)) { root.insert_or_assign(key, v); }
    }
  }
  root.insert("sideband", r.sideband.is_null() ? FlexData::make_object()
                                               : r.sideband);
  return out;
}

bool
from_flex(const FlexData& d, Record* out, std::string* err)
{
  auto fail = [&](std::string why) {
    if (err != nullptr) { *err = std::move(why); }
    return false;
  };
  if (!d.is_object()) { return fail("a pose record is a FlexData object"); }
  const auto root = d.as_object();
  if (root.contains("format")) {
    const std::string f(root.at("format").as_string(""));
    if (f != kRecordFormat) {
      return fail("a pose record of format '" + f + "', where this build "
                  "reads '" + std::string(kRecordFormat) + "'");
    }
  }
  if (!root.contains("persons")) {
    return fail("a pose record carries `persons`");
  }
  Record r;
  auto integer = [&](const char* k, std::int64_t def) {
    return root.contains(k) ? root.at(k).as_int(def) : def;
  };
  r.frame_width = (int)integer("frame_width", 0);
  r.frame_height = (int)integer("frame_height", 0);
  const std::string name =
      root.contains("skeleton")
          ? std::string(root.at("skeleton").as_string(""))
          : std::string();
  const int count = (int)integer("keypoint_count", -1);
  if (root.contains("keypoint_names")) {
    const FlexData nd = root.at("keypoint_names");
    if (!nd.is_array()) { return fail("`keypoint_names` is an array"); }
    std::vector<std::string> names;
    for (const FlexData& v : nd.as_array()) {
      names.emplace_back(v.as_string(""));
    }
    std::vector<std::pair<int, int>> links;
    if (root.contains("links")) {
      const FlexData ld = root.at("links");
      if (ld.is_array()) {
        for (const FlexData& p : ld.as_array()) {
          if (!p.is_array() || p.as_array().size() != 2) { continue; }
          links.emplace_back((int)p.as_array().at(0).as_int(-1),
                             (int)p.as_array().at(1).as_int(-1));
        }
      }
    }
    r.owned = make_owned_skeleton(name, std::move(names), links);
    r.skeleton = &r.owned->view;
  } else {
    r.skeleton = name.empty() ? nullptr : sk::skeleton_named(name);
    if (r.skeleton == nullptr && count > 0) {
      r.skeleton = sk::skeleton_for(count);
    }
    if (r.skeleton == nullptr) {
      return fail("a pose record of skeleton '" + name + "' (" +
                  std::to_string(count) + " keypoints) that names no "
                  "keypoints and no built-in layout matches");
    }
  }
  if (count >= 0 && count != r.skeleton->count) {
    return fail("a pose record says " + std::to_string(count) +
                " keypoints where its skeleton has " +
                std::to_string(r.skeleton->count));
  }
  const FlexData pd = root.at("persons");
  if (!pd.is_array()) { return fail("`persons` is an array"); }
  const std::size_t n = (std::size_t)r.skeleton->count;
  for (const FlexData& e : pd.as_array()) {
    if (!e.is_object()) { return fail("a person is an object"); }
    const auto o = e.as_object();
    Person p;
    auto num = [&](const char* k, double def) {
      return o.contains(k) ? o.at(k).as_real(def) : def;
    };
    p.box.x1 = (float)num("x1", 0.0);
    p.box.y1 = (float)num("y1", 0.0);
    p.box.x2 = (float)num("x2", 0.0);
    p.box.y2 = (float)num("y2", 0.0);
    p.box_score = (float)num("box_score", 1.0);
    p.track_id = o.contains("track_id") ? o.at("track_id").as_int(-1) : -1;
    if (!o.contains("keypoints")) {
      return fail("a person carries `keypoints`");
    }
    const FlexData kd = o.at("keypoints");
    if (!kd.is_array() || kd.as_array().size() != 3 * n) {
      return fail("a person's `keypoints` holds keypoint_count (x, y, "
                  "score) triples, " + std::to_string(3 * n) + " numbers");
    }
    p.keypoints.resize(n);
    const auto span = kd.as_real_span();
    if (span.size() == 3 * n) {
      for (std::size_t j = 0; j < n; ++j) {
        p.keypoints[j] = Keypoint{(float)span[3 * j],
                                  (float)span[3 * j + 1],
                                  (float)span[3 * j + 2]};
      }
    } else {
      const auto ka = kd.as_array();
      for (std::size_t j = 0; j < n; ++j) {
        p.keypoints[j] = Keypoint{(float)ka.at(3 * j).as_real(0.0),
                                  (float)ka.at(3 * j + 1).as_real(0.0),
                                  (float)ka.at(3 * j + 2).as_real(0.0)};
      }
    }
    for (const auto& [key, v] : o) {
      if (named_(kPersonKeys, key)) { continue; }
      if (!p.extra.is_object()) { p.extra = FlexData::make_object(); }
      p.extra.as_object().insert_or_assign(key, v);
    }
    r.persons.push_back(std::move(p));
  }
  for (const auto& [key, v] : root) {
    if (named_(kRecordKeys, key)) { continue; }
    if (!r.extra.is_object()) { r.extra = FlexData::make_object(); }
    r.extra.as_object().insert_or_assign(key, v);
  }
  r.sideband = root.contains("sideband") ? root.at("sideband")
                                         : FlexData::make_object();
  *out = std::move(r);
  return true;
}

const sk::Skeleton*
layout_named(const std::string& name)
{
  return sk::skeleton_named(name);
}

std::string
layout_names()
{
  std::string s;
  for (const sk::Skeleton* k : sk::skeletons()) {
    if (!s.empty()) { s += ", "; }
    s += k->name;
  }
  return s;
}

namespace {

// For each of `to`'s keypoints, the source keypoint it is read from; -1
// none, -2 the neck made from the shoulders.
std::vector<int>
plan_(const sk::Skeleton& from, const sk::Skeleton& to)
{
  std::unordered_map<std::string, int> exact, canon;
  for (int i = from.count - 1; i >= 0; --i) {
    exact[from.keypoints[i].name] = i;
    canon[canon_(from.keypoints[i].name)] = i;
  }
  // A canonical spelling the source holds under its own exact name wins
  // over an alias of it (COCO-WholeBody's body wrist over its hand root).
  for (const auto& [n, i] : exact) {
    if (canon_(n) == n) { canon[n] = i; }
  }
  const bool make_neck = openpose_(to) && !openpose_(from);
  std::vector<int> m((std::size_t)to.count, -1);
  for (int t = 0; t < to.count; ++t) {
    const std::string n = to.keypoints[t].name;
    if (make_neck && n == "neck") {
      m[(std::size_t)t] = -2;
      continue;
    }
    if (const auto it = exact.find(n); it != exact.end()) {
      m[(std::size_t)t] = it->second;
    } else if (const auto jt = canon.find(canon_(n)); jt != canon.end()) {
      m[(std::size_t)t] = jt->second;
    }
  }
  return m;
}

}  // namespace

int
convert_coverage(const sk::Skeleton& from, const sk::Skeleton& to)
{
  if (&from == &to) { return to.count; }
  const std::vector<int> m = plan_(from, to);
  const bool shoulders = index_of_(from, "left_shoulder") >= 0 &&
                         index_of_(from, "right_shoulder") >= 0;
  int n = 0;
  for (int v : m) { n += v >= 0 || (v == -2 && shoulders); }
  return n;
}

Record
convert(const Record& in, const sk::Skeleton& to)
{
  Record out;
  out.frame_width = in.frame_width;
  out.frame_height = in.frame_height;
  out.extra = in.extra;
  out.sideband = in.sideband;
  if (in.skeleton == &to || in.skeleton == nullptr) {
    out.skeleton = in.skeleton;
    out.owned = in.owned;
    out.persons = in.persons;
    return out;
  }
  out.skeleton = sk::skeleton_named(to.name) == &to ? &to : nullptr;
  if (out.skeleton == nullptr) {
    // A layout of its own: keep its storage alive with the record.
    std::vector<std::string> names;
    std::vector<std::pair<int, int>> links;
    for (int i = 0; i < to.count; ++i) {
      names.emplace_back(to.keypoints[i].name);
    }
    for (int l = 0; l < to.links; ++l) {
      links.emplace_back(to.link[l].a, to.link[l].b);
    }
    out.owned = make_owned_skeleton(to.name, std::move(names), links);
    out.skeleton = &out.owned->view;
  }
  const std::vector<int> m = plan_(*in.skeleton, to);
  const int ls = index_of_(*in.skeleton, "left_shoulder");
  const int rs = index_of_(*in.skeleton, "right_shoulder");
  for (const Person& p : in.persons) {
    Person q;
    q.box = p.box;
    q.box_score = p.box_score;
    q.track_id = p.track_id;
    q.extra = p.extra;
    q.keypoints.assign((std::size_t)to.count, Keypoint{0.0f, 0.0f, 0.0f});
    for (int t = 0; t < to.count; ++t) {
      const int s = m[(std::size_t)t];
      if (s >= 0 && s < (int)p.keypoints.size()) {
        q.keypoints[(std::size_t)t] = p.keypoints[(std::size_t)s];
      } else if (s == -2 && ls >= 0 && rs >= 0 &&
                 ls < (int)p.keypoints.size() &&
                 rs < (int)p.keypoints.size()) {
        // DWPose's neck: the shoulders' mean, scored 1 where both
        // shoulders score over 0.3, else 0.
        const Keypoint& a = p.keypoints[(std::size_t)ls];
        const Keypoint& b = p.keypoints[(std::size_t)rs];
        q.keypoints[(std::size_t)t] =
            Keypoint{(a.x + b.x) * 0.5f, (a.y + b.y) * 0.5f,
                     a.score > 0.3f && b.score > 0.3f ? 1.0f : 0.0f};
      }
    }
    out.persons.push_back(std::move(q));
  }
  return out;
}

}  // namespace pose
}  // namespace vpipe
