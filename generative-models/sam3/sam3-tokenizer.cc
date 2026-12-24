#include "generative-models/sam3/sam3-tokenizer.h"

#include "common/flex-data.h"

#include <CoreFoundation/CoreFoundation.h>

#include <algorithm>
#include <climits>
#include <fstream>
#include <sstream>
#include <unordered_map>

namespace vpipe::genai::sam3 {

namespace {

enum class Cls { kSpace, kLetter, kDigit, kOther };

Cls
classify_(std::uint32_t cp)
{
  if (cp < 0x80) {
    if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) {
      return Cls::kLetter;
    }
    if (cp >= '0' && cp <= '9') { return Cls::kDigit; }
    if (cp == ' ' || (cp >= 0x09 && cp <= 0x0D)) { return Cls::kSpace; }
    return Cls::kOther;
  }
  static const CFCharacterSetRef ws =
      CFCharacterSetGetPredefined(kCFCharacterSetWhitespaceAndNewline);
  static const CFCharacterSetRef letter =
      CFCharacterSetGetPredefined(kCFCharacterSetLetter);   // L* + M*
  static const CFCharacterSetRef mark =
      CFCharacterSetGetPredefined(kCFCharacterSetNonBase);  // M*
  static const CFCharacterSetRef digit =
      CFCharacterSetGetPredefined(kCFCharacterSetDecimalDigit);
  const auto c = static_cast<UTF32Char>(cp);
  if (CFCharacterSetIsLongCharacterMember(ws, c)) { return Cls::kSpace; }
  if (CFCharacterSetIsLongCharacterMember(mark, c)) { return Cls::kOther; }
  if (CFCharacterSetIsLongCharacterMember(letter, c)) { return Cls::kLetter; }
  if (CFCharacterSetIsLongCharacterMember(digit, c)) { return Cls::kDigit; }
  return Cls::kOther;
}

// UTF-8 -> NFC -> lowercase, as code points.
std::vector<std::uint32_t>
normalize_(const std::string& s)
{
  std::vector<std::uint32_t> out;
  CFStringRef cs = CFStringCreateWithBytes(
      kCFAllocatorDefault, reinterpret_cast<const UInt8*>(s.data()),
      (CFIndex)s.size(), kCFStringEncodingUTF8, false);
  if (cs == nullptr) { return out; }
  CFMutableStringRef m = CFStringCreateMutableCopy(kCFAllocatorDefault, 0,
                                                   cs);
  CFRelease(cs);
  CFStringNormalize(m, kCFStringNormalizationFormC);
  CFStringLowercase(m, nullptr);
  const CFIndex n = CFStringGetLength(m);
  CFIndex used = 0;
  CFStringGetBytes(m, CFRangeMake(0, n), kCFStringEncodingUTF32LE, 0, false,
                   nullptr, 0, &used);
  std::vector<UInt8> buf((std::size_t)used);
  CFStringGetBytes(m, CFRangeMake(0, n), kCFStringEncodingUTF32LE, 0, false,
                   buf.data(), used, nullptr);
  CFRelease(m);
  out.resize(buf.size() / 4);
  for (std::size_t i = 0; i < out.size(); ++i) {
    out[i] = (std::uint32_t)buf[4 * i] | ((std::uint32_t)buf[4 * i + 1] << 8) |
             ((std::uint32_t)buf[4 * i + 2] << 16) |
             ((std::uint32_t)buf[4 * i + 3] << 24);
  }
  return out;
}

void
utf8_put_(std::string* s, std::uint32_t cp)
{
  if (cp < 0x80) {
    s->push_back((char)cp);
  } else if (cp < 0x800) {
    s->push_back((char)(0xC0 | (cp >> 6)));
    s->push_back((char)(0x80 | (cp & 0x3F)));
  } else if (cp < 0x10000) {
    s->push_back((char)(0xE0 | (cp >> 12)));
    s->push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
    s->push_back((char)(0x80 | (cp & 0x3F)));
  } else {
    s->push_back((char)(0xF0 | (cp >> 18)));
    s->push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
    s->push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
    s->push_back((char)(0x80 | (cp & 0x3F)));
  }
}

// GPT-2's bytes_to_unicode: each byte as one printable code point.
const std::vector<std::string>&
byte_chars_()
{
  static const std::vector<std::string> t = [] {
    std::vector<int> bs;
    for (int b = '!'; b <= '~'; ++b) { bs.push_back(b); }
    for (int b = 0xA1; b <= 0xAC; ++b) { bs.push_back(b); }
    for (int b = 0xAE; b <= 0xFF; ++b) { bs.push_back(b); }
    std::vector<std::uint32_t> cs(256, 0);
    std::vector<bool> have(256, false);
    for (int b : bs) {
      cs[(std::size_t)b] = (std::uint32_t)b;
      have[(std::size_t)b] = true;
    }
    std::uint32_t n = 0;
    for (int b = 0; b < 256; ++b) {
      if (!have[(std::size_t)b]) { cs[(std::size_t)b] = 256 + n++; }
    }
    std::vector<std::string> out(256);
    for (int b = 0; b < 256; ++b) {
      utf8_put_(&out[(std::size_t)b], cs[(std::size_t)b]);
    }
    return out;
  }();
  return t;
}

}  // namespace

struct ClipTokenizer::Impl {
  std::unordered_map<std::string, std::int32_t> vocab;
  std::unordered_map<std::string, int> ranks;   // "a b" -> rank
  mutable std::unordered_map<std::string, std::vector<std::int32_t>> cache;
};

ClipTokenizer::ClipTokenizer() : _p(std::make_unique<Impl>()) {}
ClipTokenizer::~ClipTokenizer() = default;

std::unique_ptr<ClipTokenizer>
ClipTokenizer::load(const std::string& json_path, std::string* err)
{
  std::ifstream f(json_path);
  if (!f) {
    if (err != nullptr) { *err = "cannot read " + json_path; }
    return nullptr;
  }
  std::stringstream ss;
  ss << f.rdbuf();
  FlexData doc;
  try {
    doc = FlexData::from_json(ss.str());
  } catch (const std::exception& e) {
    if (err != nullptr) { *err = json_path + ": " + e.what(); }
    return nullptr;
  }
  if (!doc.is_object() || !doc.as_object().contains("model")) {
    if (err != nullptr) { *err = json_path + ": no model"; }
    return nullptr;
  }
  const FlexData model = doc.as_object().at("model");
  if (!model.is_object() || !model.as_object().contains("vocab") ||
      !model.as_object().contains("merges")) {
    if (err != nullptr) { *err = json_path + ": no vocab / merges"; }
    return nullptr;
  }
  std::unique_ptr<ClipTokenizer> t(new ClipTokenizer());
  const FlexData vocab = model.as_object().at("vocab");
  for (const auto& [k, v] : vocab.as_object()) {
    t->_p->vocab.emplace(std::string(k), (std::int32_t)v.as_int());
  }
  const FlexData merges = model.as_object().at("merges");
  int r = 0;
  for (const FlexData& m : merges.as_array()) {
    std::string key;
    if (m.is_string()) {
      key = std::string(m.as_string());
    } else if (m.is_array() && m.as_array().size() == 2) {
      key = std::string(m.as_array().at(0).as_string()) + " " +
            std::string(m.as_array().at(1).as_string());
    } else {
      continue;
    }
    t->_p->ranks.emplace(std::move(key), r++);
  }
  if (t->_p->vocab.size() < 1000 || r == 0) {
    if (err != nullptr) { *err = json_path + ": an empty BPE"; }
    return nullptr;
  }
  return t;
}

std::vector<std::int32_t>
ClipTokenizer::encode_words(const std::string& text) const
{
  const std::vector<std::uint32_t> cps = normalize_(text);
  // The CLIP split over the normalized text (whitespace runs collapse to
  // one space, which the split then drops).
  std::vector<std::string> words;
  const std::size_t n = cps.size();
  std::size_t i = 0;
  auto is_ = [&](std::size_t k, char c) {
    return k < n && cps[k] == (std::uint32_t)c;
  };
  while (i < n) {
    const Cls c = classify_(cps[i]);
    if (c == Cls::kSpace) { ++i; continue; }
    std::string w;
    if (cps[i] == '\'') {
      // 's 't 're 've 'm 'll 'd (lowercase already).
      std::size_t len = 0;
      if (is_(i + 1, 's') || is_(i + 1, 't') || is_(i + 1, 'm') ||
          is_(i + 1, 'd')) {
        len = 2;
      } else if ((is_(i + 1, 'r') && is_(i + 2, 'e')) ||
                 (is_(i + 1, 'v') && is_(i + 2, 'e')) ||
                 (is_(i + 1, 'l') && is_(i + 2, 'l'))) {
        len = 3;
      }
      if (len > 0) {
        for (std::size_t k = 0; k < len; ++k) { utf8_put_(&w, cps[i + k]); }
        words.push_back(std::move(w));
        i += len;
        continue;
      }
    }
    if (c == Cls::kLetter) {
      while (i < n && classify_(cps[i]) == Cls::kLetter) {
        utf8_put_(&w, cps[i++]);
      }
    } else if (c == Cls::kDigit) {
      utf8_put_(&w, cps[i++]);
    } else {
      // [^\s\p{L}\p{N}]+ -- an apostrophe that starts no contraction is
      // one of these and runs on with the rest.
      while (i < n && classify_(cps[i]) == Cls::kOther) {
        utf8_put_(&w, cps[i++]);
      }
    }
    words.push_back(std::move(w));
  }
  std::vector<std::int32_t> ids;
  const auto& bc = byte_chars_();
  for (const std::string& w : words) {
    auto hit = _p->cache.find(w);
    if (hit != _p->cache.end()) {
      ids.insert(ids.end(), hit->second.begin(), hit->second.end());
      continue;
    }
    std::vector<std::string> parts;
    for (unsigned char b : w) { parts.push_back(bc[b]); }
    if (parts.empty()) { continue; }
    parts.back() += "</w>";
    while (parts.size() > 1) {
      int best = INT_MAX;
      std::size_t at = 0;
      for (std::size_t k = 0; k + 1 < parts.size(); ++k) {
        auto it = _p->ranks.find(parts[k] + " " + parts[k + 1]);
        if (it != _p->ranks.end() && it->second < best) {
          best = it->second;
          at = k;
        }
      }
      if (best == INT_MAX) { break; }
      // Merge every occurrence of that pair, left to right.
      const std::string a = parts[at], b = parts[at + 1];
      std::vector<std::string> next;
      for (std::size_t k = 0; k < parts.size();) {
        if (k + 1 < parts.size() && parts[k] == a && parts[k + 1] == b) {
          next.push_back(a + b);
          k += 2;
        } else {
          next.push_back(parts[k]);
          ++k;
        }
      }
      parts.swap(next);
    }
    std::vector<std::int32_t> wid;
    for (const std::string& p : parts) {
      auto it = _p->vocab.find(p);
      wid.push_back(it != _p->vocab.end() ? it->second : kEos);
    }
    _p->cache.emplace(w, wid);
    ids.insert(ids.end(), wid.begin(), wid.end());
  }
  return ids;
}

void
ClipTokenizer::encode(const std::string& text, std::int32_t ids[kContext],
                      std::int32_t mask[kContext], bool* truncated) const
{
  std::vector<std::int32_t> w = encode_words(text);
  const bool cut = w.size() > (std::size_t)(kContext - 2);
  if (cut) { w.resize(kContext - 2); }
  if (truncated != nullptr) { *truncated = cut; }
  int k = 0;
  ids[k++] = kBos;
  for (std::int32_t id : w) { ids[k++] = id; }
  ids[k++] = kEos;
  for (int j = 0; j < kContext; ++j) { mask[j] = j < k ? 1 : 0; }
  for (; k < kContext; ++k) { ids[k] = kEos; }
}

}  // namespace vpipe::genai::sam3
