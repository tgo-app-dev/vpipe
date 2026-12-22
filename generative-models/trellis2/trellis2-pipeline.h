#ifndef VPIPE_GENERATIVE_MODELS_TRELLIS2_TRELLIS2_PIPELINE_H
#define VPIPE_GENERATIVE_MODELS_TRELLIS2_TRELLIS2_PIPELINE_H

#include "generative-models/pixal3d/metal-pixal3d-condition.h"
#include "generative-models/trellis2/trellis2-voxels.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace vpipe {
class SessionContextIntf;
namespace metal_compute {
class MetalCompute;
}
namespace genai {

class MetalDinov3;
class MetalTrellis2Decoder;
class MetalTrellis2Dit;
class WeightSet;

// TRELLIS.2 IMAGE TO 3D (microsoft/TRELLIS.2, MIT; Trellis2ImageTo3DPipeline):
// a picture with an alpha channel -> a mesh with PBR attributes a vertex.
//
//   picture -> crop to the alpha's box, premultiply, DINOv3 at 512 and
//     at 1024 (every token, layer-normed)
//   -> the sparse structure: a flow over a 16^3 x 8 latent, decoded to
//     64^3 occupancy, pooled to 32^3
//   -> the shape latent at 512 (32^3 voxels), decoded four levels to
//     its voxels at 512^3, quantized to 64^3: the 1024 structure (the
//     resolution stepped down by 128 while it holds more than max_tokens)
//   -> the shape latent at 1024 on it, then the texture latent on that
//     (its input the shape latent beside the noise)
//   -> both decoded (the texture decoder following the shape decoder's
//     subdivisions, so their voxels line up), the mesh from the shape's
//     dual grid, a vertex's attributes its voxel's.
//
// The reference's noise is torch's CPU generator from the seed, drawn in
// that order (the structure, the shape at 512, at 1024, the texture);
// this draws the same. Its background removal (RMBG-2.0) is not here: a
// picture without transparency is refused.
//
// Models load at the stage that needs them and go after it, unless
// `keep_models` (one at a time is ~3 GB of the ~17 GB of checkpoints).
//
// PIXAL3D (TencentARC/Pixal3D, MIT; its pipeline_mv.json) is the same
// cascade on POSED VIEWS: its four flow models (*_mv) take, beside the
// pictures' class and register tokens, each voxel's own feature lifted
// out of the views (MetalPixal3dCondition: the DINOv3 patch map and, past
// the structure, NAF's upsampled map at the voxel's projection, averaged
// over the views). run_views() runs it. Its cascade is the reference's:
// 1024 or 1536 (its default), the structure quantized to resolution / 16
// rounding (c + 0.5) / 512 x (grid - 1), the resolution stepped down by 128
// while the structure holds max_tokens or more. Pixal3D ships its own
// sparse-structure decoder; its shape and texture decoders are
// TRELLIS.2's, byte for byte.
class Trellis2 {
 public:
  struct Paths {
    std::string root;     // microsoft/TRELLIS.2-4B (pipeline.json, ckpts/)
    std::string ss_dec;   // its sparse-structure decoder .safetensors
    std::string dino;     // facebook/dinov3-vitl16-pretrain-lvd1689m
    // Pixal3D (pipeline_mv.json in root): NAF's naf_release.pth.
    bool pixal3d = false;
    std::string naf;
  };
  // `root` and where the two companions live: beside it in the models
  // tree (<models>/microsoft/TRELLIS-image-large, <models>/facebook/
  // dinov3-...), or named.
  // For Pixal3D also NAF's weights: beside it (<models>/valeoai/NAF) or
  // named (the .pth or its directory).
  static bool resolve(const std::string& root, const std::string& ss_dec,
                      const std::string& dino, Paths* out, std::string* err,
                      const std::string& naf = {});
  // Whether `root` is Pixal3D's (pipeline_mv.json).
  static bool is_pixal3d(const std::string& root);

  struct Stage {
    int steps = 12;
    trellis2::Guidance guide;
    double rescale_t = 3.0;
  };
  struct Options {
    std::uint64_t seed = 42;
    // "1024_cascade" or "512" (TRELLIS.2); "1024_cascade" or
    // "1536_cascade" (Pixal3D). read_pipeline() sets the release's.
    std::string pipeline = "1024_cascade";
    int max_tokens = 49152;   // Pixal3D's cascade steps down past it
    bool texture = true;          // false: the shape alone
    bool keep_volume = false;     // keep the texture voxels (to bake)
    bool keep_models = false;
    Stage ss, shape, tex;         // from pipeline.json unless changed
    // The flow models' accelerated modes (matrix cores only; see
    // MetalTrellis2Dit::Config): Sage 0 / 1 QK / 2 + P*V, the int8 GEMM
    // tier -1 off / 0 accurate / 1 fast / 2 token / 3 token_plain.
    int sage = 0;
    int i8_tier = -1;
    bool autotune = true;
    // Told the last stage's token count once its structure is known, before
    // anything the size follows is allocated (the stage revises its
    // booking there).
    std::function<void(std::size_t tokens)> structure;
  };
  // pipeline.json's samplers and normalizations into `o` (Pixal3D's
  // pipeline_mv.json where it is there).
  static bool read_pipeline(const std::string& root, Options* o,
                            std::vector<float>* shape_mean,
                            std::vector<float>* shape_std,
                            std::vector<float>* tex_mean,
                            std::vector<float>* tex_std, std::string* err);

  static std::unique_ptr<Trellis2>
  open(const Paths& paths, metal_compute::MetalCompute* mc,
       const SessionContextIntf* session, std::string* err);
  ~Trellis2();
  // pipeline.json's samplers: start a run's Options from these.
  const Options& defaults() const;

  struct Result {
    trellis2::Mesh mesh;   // glTF-free: the reference's frame
    // Per vertex (index for index with mesh.positions) when textured:
    // base colour, metallic, roughness, alpha, 0..1.
    std::vector<float> attrs;           // [V, 6]
    // The texture's voxel volume, for baking (textured runs; the mesh
    // vertices' attrs before compaction): coords [N, 3] at `resolution`,
    // feats [N, 6] as attrs.
    std::vector<std::int32_t> voxel_xyz;
    std::vector<float> voxel_attrs;
    int resolution = 0;                 // the voxel grid the mesh is on
    std::size_t tokens = 0;             // the 1024 stage's
    double flops = 0;
    // The run's phases in order -- encode, structure, shape512,
    // shape1024 (the cascade), texture (textured), decode -- each its wall
    // seconds (its models' loads included) and the FLOPs its models
    // counted (GpuFlopsTally: the same figure the FLOP meter is credited).
    struct Phase {
      const char* name;
      double seconds;
      double flops;
    };
    std::vector<Phase> phases;
    // Engagement of the accelerated paths, summed over the run's models:
    // the flow models' GEMMs on the int8 route, their attentions on Sage's
    // int8 (the QK alone, and with the P*V), the decoders' convolutions on
    // the matrix cores.
    long i8_gemms = 0, sage_qk = 0, sage_pv8 = 0, nax_convs = 0;
  };
  // `rgba` planar u8 [4, h, w]. `progress(fraction, what)`, `stop()` asked
  // between forwards (a stop returns false with an empty error).
  bool run(const std::uint8_t* rgba, int h, int w, const Options& o,
           Result* out, std::string* err,
           const std::function<void(double, const char*)>& progress = {},
           const std::function<bool()>& stop = {});
  // Pixal3D: the posed views (the first the front) and their mesh scale.
  bool run_views(std::vector<MetalPixal3dCondition::View> views,
                 float mesh_scale, const Options& o, Result* out,
                 std::string* err,
                 const std::function<void(double, const char*)>& progress =
                     {},
                 const std::function<bool()>& stop = {});

  // The cropped, premultiplied RGB picture the condition sees (planar u8
  // [3, s, s]), as the reference's preprocess_image makes it; false where
  // the alpha has no opaque pixel or the picture has no transparency.
  static bool preprocess(const std::uint8_t* rgba, int h, int w,
                         std::vector<std::uint8_t>* rgb, int* side,
                         std::string* err);
  // The normalized pixels DINOv3 reads at `size`.
  static std::vector<float> dino_pixels(const std::vector<std::uint8_t>& rgb,
                                        int side, int size);

  // What a run holds at its largest beside nothing else, for a last stage
  // of `tokens` voxels (0: the launch's guess): the decoders and the final
  // level's working set when that is the larger (it is, past ~3k tokens),
  // else a flow model, the shape decoder and the condition.
  // At the flow models' accelerated modes (Options' sage, i8_tier,
  // autotune): a holding tier holds less, the int8 context and Sage's
  // prologue more.
  // Pixal3D (`views` > 0): the flows' projected features and the
  // condition's working set (NAF's maps at 1024, the views' DINOv3 tokens
  // at both sizes) besides.
  static std::uint64_t run_bytes(std::size_t tokens, bool texture,
                                 int i8_tier = -1, bool autotune = true,
                                 int sage = 0, int views = 0);
  static constexpr std::size_t kPlanTokens = 20000;

  // The cascade's structure: the shape decoder's voxels at 512^3 brought
  // to resolution `hr` / 16, unique, in lexicographic order. TRELLIS.2's
  // (c + 0.5) / 512 x grid truncated; Pixal3D's x (grid - 1) rounded half
  // to even (both f32).
  static std::vector<std::int32_t>
  cascade_coords(const std::vector<std::int32_t>& xyz512, int hr,
                 bool pixal3d);

 private:
  Trellis2() = default;
  // A stage's condition set on its flow model: which 0 the structure, 1
  // the shape at 512, 2 the shape at the cascade's resolution, 3 the
  // texture; the voxels on a `grid`^3 lattice.
  using CondFn = std::function<bool(MetalTrellis2Dit&, int which,
                                    const std::vector<std::int32_t>& xyz,
                                    int grid, std::string* err)>;
  bool run_(const std::function<bool(std::string*)>& encode,
            const CondFn& cond, const Options& o, Result* out,
            std::string* err,
            const std::function<void(double, const char*)>& progress,
            const std::function<bool()>& stop);
  const char* name_(int which, bool cascade) const;
  bool flow_(MetalTrellis2Dit& m, const Stage& st,
             const std::vector<std::int32_t>& xyz, std::vector<float>* x,
             const std::vector<float>* concat, int in_ch,
             const std::function<bool()>& stop, double p0, double p1,
             const char* what,
             const std::function<void(double, const char*)>& progress,
             std::string* err);
  std::unique_ptr<MetalTrellis2Dit> dit_(const std::string& name,
                                         const Options& o, std::string* err);
  std::unique_ptr<MetalTrellis2Decoder> dec_(const std::string& file,
                                             std::string* err);

  Paths _paths;
  metal_compute::MetalCompute* _mc = nullptr;
  const SessionContextIntf* _session = nullptr;
  std::vector<float> _sm, _ss, _tm, _ts;
  Options _defaults;
  double _flops = 0;
};

}  // namespace genai
}  // namespace vpipe

#endif
