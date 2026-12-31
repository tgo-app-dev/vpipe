#include "stages/vision/apple-face-detect.h"

#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <Vision/Vision.h>

namespace vpipe {
namespace face {

bool
detect_faces(const std::uint8_t* rgb, int w, int h,
             std::vector<DetectedFace>* out, std::string* why)
{
  out->clear();
  if (rgb == nullptr || w <= 0 || h <= 0) {
    if (why != nullptr) { *why = "no picture"; }
    return false;
  }
  @autoreleasepool {
    CVPixelBufferRef pb = nullptr;
    NSDictionary* attrs = @{
      (id)kCVPixelBufferIOSurfacePropertiesKey : @{},
    };
    if (CVPixelBufferCreate(kCFAllocatorDefault, (size_t)w, (size_t)h,
                            kCVPixelFormatType_32BGRA,
                            (__bridge CFDictionaryRef)attrs,
                            &pb) != kCVReturnSuccess ||
        pb == nullptr) {
      if (why != nullptr) { *why = "CVPixelBufferCreate failed"; }
      return false;
    }
    CVPixelBufferLockBaseAddress(pb, 0);
    auto* base = static_cast<std::uint8_t*>(CVPixelBufferGetBaseAddress(pb));
    const size_t stride = CVPixelBufferGetBytesPerRow(pb);
    const std::size_t plane = (std::size_t)w * h;
    for (int y = 0; y < h; ++y) {
      std::uint8_t* d = base + (size_t)y * stride;
      const std::size_t r0 = (std::size_t)y * w;
      for (int x = 0; x < w; ++x) {
        d[4 * x + 0] = rgb[2 * plane + r0 + x];
        d[4 * x + 1] = rgb[plane + r0 + x];
        d[4 * x + 2] = rgb[r0 + x];
        d[4 * x + 3] = 255;
      }
    }
    CVPixelBufferUnlockBaseAddress(pb, 0);
    VNDetectFaceRectanglesRequest* req =
        [[VNDetectFaceRectanglesRequest alloc] init];
    VNImageRequestHandler* handler =
        [[VNImageRequestHandler alloc] initWithCVPixelBuffer:pb options:@{}];
    NSError* err = nil;
    const BOOL ok = [handler performRequests:@[ req ] error:&err];
    CVPixelBufferRelease(pb);
    if (!ok) {
      if (why != nullptr) {
        *why = err != nil ? std::string([[err localizedDescription]
                                            UTF8String])
                          : "the request failed";
      }
      return false;
    }
    for (VNFaceObservation* o in req.results) {
      // Normalized, bottom-left origin.
      const CGRect b = o.boundingBox;
      DetectedFace f;
      f.w = b.size.width * w;
      f.h = b.size.height * h;
      f.x = b.origin.x * w;
      f.y = (1.0 - b.origin.y - b.size.height) * h;
      f.confidence = o.confidence;
      if (o.roll != nil) { f.roll = o.roll.doubleValue; }
      if (o.yaw != nil) { f.yaw = o.yaw.doubleValue; }
      out->push_back(f);
    }
  }
  return true;
}

}  // namespace face
}  // namespace vpipe
