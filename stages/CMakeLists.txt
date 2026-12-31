# stages: all pipeline stage implementations. Grouped on disk:
#   audio-video/  -- multimedia (ffmpeg) capture / decode / encode / stream
#   vision/       -- traditional computer vision (detection / tracking / overlay)
#   mesh/         -- 3D meshes: the vpipe.mesh/1 format, glTF I/O
#   (root)        -- generic, LM-driven, and CoreML audio-ML stages
# Each stage keeps its original build gate (always / APPLE / VPIPE_BUILD_
# APPLE_SILICON); the gate, not the directory, decides where its sources go.

set(LOCAL_SOURCES
  # vpipe/system-monitor.h: every build (a stub off Apple Silicon).
  system-monitor.cc
  # generic (always built)
  buffer-stage.cc
  call-stage.cc
  chrono-stage.cc
  external-input-stage.cc
  external-tap-stage.cc
  load-audio-stage.cc
  load-image-stage.cc
  image-decode.cc
  training-dataset-stage.cc
  optimizer-select-stage.cc
  train-lora-stage.cc
  train-lora-split.cc
  train-lora-families.cc
  load-text-stage.cc
  load-video-stage.cc
  lora-fuse-stage.cc
  model-select-stage.cc
  diffusion-sampler-select-stage.cc
  sampler-select-stage.cc
  save-image-stage.cc
  save-video-stage.cc
  media-remux-stage.cc
  rgb-to-video-stage.cc
  generate-video-stage.cc
  latent-preview.cc
  wan2-model-config-stage.cc
  minimax-h3-model-config-stage.cc
  flashvsr-src-encoder-stage.cc
  flux2-model-config-stage.cc
  flux3-model-config-stage.cc
  fibo2-model-config-stage.cc
  ideogram46-model-config-stage.cc
  moss-image-model-config-stage.cc
  krea2-model-config-stage.cc
  boogu-image-model-config-stage.cc
  qwen-image-21-model-config-stage.cc
  z-image-model-config-stage.cc
  qwen-image-edit-model-config-stage.cc
  vosr-model-config-stage.cc
  flashvsr-model-config-stage.cc
  magi2-model-config-stage.cc
  scheduler-select-stage.cc
  diffusion-conditioner-stage.cc
  generate-image-stage.cc
  audio-vae-decode-stage.cc
  audio-vae-encode-stage.cc
  vae-decode-stage.cc
  wavelet-color-fix.cc
  color-fix.cc
  beat-tracker.cc
  vae-encode-stage.cc
  video-ref-encoder-stage.cc
  model-catalog.cc
  model-memory.cc
  output-path.cc
  model-detect.cc
  minimax-h3-parts.cc
  model-fetch-stage.cc
  model-register-stage.cc
  model-remove-stage.cc
  model-registry.cc
  model-source.cc
  passthrough-stage.cc
  qwen-asr-tokenizer.cc
  rest-client-stage.cc
  resumable-fetch.cc
  xet-fetch.cc
  save-text-stage.cc
  shell-stage.cc
  text-input-stage.cc
  tensor-buffer.cc
  text-prompt-stage.cc
  videos-db-cleanup-stage.cc
  # mesh (always built)
  mesh/mesh-format.cc
  mesh/gltf-io.cc
  mesh/load-mesh-stage.cc
  mesh/png-codec.cc
  mesh/save-mesh-stage.cc
  mesh/generate-mesh-stage.cc
  gaussians/gaussians-format.cc
  gaussians/gaussians-family.cc
  camera-record.cc
  gaussians/depth-anything3-family.cc
  gaussians/nopo4d-family.cc
  gaussians/save-gaussians-stage.cc
  gaussians/generate-gaussians-stage.cc
  gaussians/triposplat-model-config-stage.cc
  gaussians/nopo4d-model-config-stage.cc
  mesh/pixal3d-views.cc
  mesh/mesh-tools.cc
  # vision (always built)
  vision/byte-track-stage.cc
  vision/detection-overlay-stage.cc
  # audio-video (always built; ffmpeg dlopen'd at runtime)
  audio-video/audio-to-pcm-stage.cc
  audio-video/compare-image-stage.cc
  audio-video/create-mask-stage.cc
  audio-video/hls-broadcast-stage.cc
  audio-video/preview-stage.cc
  audio-video/video-to-rgb-stage.cc
)
set(LOCAL_HEADERS
  # generic
  buffer-stage.h
  call-stage.h
  chrono-stage.h
  load-audio-stage.h
  load-image-stage.h
  image-decode.h
  training-dataset-stage.h
  optimizer-select-stage.h
  train-lora-stage.h
  load-text-stage.h
  load-video-stage.h
  model-catalog.h
  model-detect.h
  model-fetch-stage.h
  model-register-stage.h
  model-remove-stage.h
  model-memory-host.h
  model-registry.h
  model-select-stage.h
  output-path.h
  passthrough-stage.h
  qwen-asr-tokenizer.h
  rest-client-stage.h
  save-image-stage.h
  save-text-stage.h
  save-video-stage.h
  rgb-to-video-stage.h
  generate-video-stage.h
  wan2-model-config-stage.h
  minimax-h3-model-config-stage.h
  latent-preview.h
  flashvsr-src-encoder-stage.h
  flux2-model-config-stage.h
  flux3-model-config-stage.h
  fibo2-model-config-stage.h
  ideogram46-model-config-stage.h
  moss-image-model-config-stage.h
  krea2-model-config-stage.h
  boogu-image-model-config-stage.h
  qwen-image-21-model-config-stage.h
  qwen-image-edit-model-config-stage.h
  model-config-source.h
  shell-stage.h
  external-input-stage.h
  external-tap-stage.h
  tensor-buffer.h
  text-input-stage.h
  text-prompt-stage.h
  trigger-beat.h
  videos-db-cleanup-stage.h
  # mesh
  mesh/mesh-format.h
  mesh/gltf-io.h
  mesh/load-mesh-stage.h
  mesh/png-codec.h
  mesh/save-mesh-stage.h
  mesh/mesh-tools.h
  mesh/generate-mesh-stage.h
  # vision
  vision/byte-track-stage.h
  vision/detection-overlay-stage.h
  vision/detection-overlay-font5x7.h
  # audio-video
  audio-video/audio-to-pcm-stage.h
  audio-video/compare-image-stage.h
  audio-video/create-mask-stage.h
  audio-video/hls-broadcast-stage.h
  audio-video/preview-stage.h
  audio-video/video-to-rgb-stage.h
  audio-video/video-tokens.h
)
if(APPLE)
  # avfoundation device capture + ONVIF discovery (Apple-only APIs).
  list(APPEND LOCAL_SOURCES audio-video/audio-capture-stage.cc)
  list(APPEND LOCAL_HEADERS audio-video/audio-capture-stage.h)
  list(APPEND LOCAL_SOURCES audio-video/video-capture-stage.cc)
  list(APPEND LOCAL_HEADERS audio-video/video-capture-stage.h)
  list(APPEND LOCAL_SOURCES audio-video/rtsp-capture-stage.cc)
  list(APPEND LOCAL_HEADERS audio-video/rtsp-capture-stage.h)
  list(APPEND LOCAL_SOURCES onvif-discovery-stage.cc)
  list(APPEND LOCAL_HEADERS onvif-discovery-stage.h)
endif()
# Stages on the apple-silicon axis (VPIPE_BUILD_APPLE_SILICON): the metal/
# no-MLX LM stages, the apple-silicon-typed AV stages, and the CoreML-driven
# stages (moved from apple-silicon/coreml/ -- they keep using that dir's
# coreml-model-manager / coreml-cpp library).
if(VPIPE_BUILD_APPLE_SILICON)
  # audio-video on the apple-silicon axis (TensorBeatPayload / metal image ops)
  list(APPEND LOCAL_SOURCES save-audio-stage.cc)
  list(APPEND LOCAL_HEADERS save-audio-stage.h)
  list(APPEND LOCAL_SOURCES audio-video/temporal-decimation-stage.cc)
  list(APPEND LOCAL_HEADERS audio-video/temporal-decimation-stage.h)
  list(APPEND LOCAL_SOURCES audio-video/image-resample-stage.cc)
  list(APPEND LOCAL_HEADERS audio-video/image-resample-stage.h)
  list(APPEND LOCAL_SOURCES audio-video/image-levels-stage.cc)
  list(APPEND LOCAL_HEADERS audio-video/image-levels-stage.h)
  list(APPEND LOCAL_SOURCES audio-video/content-aware-continuation-stage.cc)
  list(APPEND LOCAL_HEADERS audio-video/content-aware-continuation-stage.h)
  list(APPEND LOCAL_SOURCES audio-video/alpha-mix-stage.cc)
  list(APPEND LOCAL_HEADERS audio-video/alpha-mix-stage.h)
  list(APPEND LOCAL_SOURCES audio-video/diff-snapback.cc)
  list(APPEND LOCAL_HEADERS audio-video/diff-snapback.h)
  list(APPEND LOCAL_SOURCES audio-video/diff-snapback-stage.cc)
  list(APPEND LOCAL_HEADERS audio-video/diff-snapback-stage.h)
  list(APPEND LOCAL_SOURCES save-tensor-stage.cc)
  list(APPEND LOCAL_HEADERS save-tensor-stage.h)
  list(APPEND LOCAL_SOURCES load-tensor-stage.cc)
  list(APPEND LOCAL_HEADERS load-tensor-stage.h)
  list(APPEND LOCAL_SOURCES tensor-list-stage.cc)
  list(APPEND LOCAL_HEADERS tensor-list-stage.h)
  list(APPEND LOCAL_SOURCES audio-video/temporal-resample-stage.cc)
  list(APPEND LOCAL_HEADERS audio-video/temporal-resample-stage.h)
  list(APPEND LOCAL_SOURCES audio-video/relayvsr-upscale-stage.cc)
  list(APPEND LOCAL_HEADERS audio-video/relayvsr-upscale-stage.h)
  list(APPEND LOCAL_SOURCES audio-video/seedvr2-upscale-stage.cc)
  list(APPEND LOCAL_HEADERS audio-video/seedvr2-upscale-stage.h)
  list(APPEND LOCAL_SOURCES audio-video/vidu-s3-generate-stage.cc)
  list(APPEND LOCAL_HEADERS audio-video/vidu-s3-generate-stage.h)
  list(APPEND LOCAL_SOURCES kandinsky-image-sr-stage.cc)
  list(APPEND LOCAL_HEADERS kandinsky-image-sr-stage.h)
  list(APPEND LOCAL_SOURCES esrgan-upscale-stage.cc)
  list(APPEND LOCAL_HEADERS esrgan-upscale-stage.h)
  list(APPEND LOCAL_SOURCES magi2-references-stage.cc)
  list(APPEND LOCAL_HEADERS magi2-references-stage.h)
  list(APPEND LOCAL_SOURCES audio-video/audio-temporal-resample-stage.cc)
  list(APPEND LOCAL_HEADERS audio-video/audio-temporal-resample-stage.h)
  list(APPEND LOCAL_SOURCES audio-video/temporal-stack-stage.cc)
  list(APPEND LOCAL_HEADERS audio-video/temporal-stack-stage.h)
  list(APPEND LOCAL_SOURCES audio-video/temporal-slice-stage.cc)
  list(APPEND LOCAL_HEADERS audio-video/temporal-slice-stage.h)
  # LM-driven stages (self-contained metal/no-MLX path)
  list(APPEND LOCAL_SOURCES audio-transcribe-stage.cc)
  list(APPEND LOCAL_HEADERS audio-transcribe-stage.h)
  list(APPEND LOCAL_SOURCES realtime-vqa-stage.cc)
  list(APPEND LOCAL_HEADERS realtime-vqa-stage.h)
  list(APPEND LOCAL_SOURCES text-chat-stage.cc)
  list(APPEND LOCAL_HEADERS text-chat-stage.h)
  list(APPEND LOCAL_SOURCES multi-chat-stage.cc)
  list(APPEND LOCAL_SOURCES lm-media-encode.cc)
  list(APPEND LOCAL_HEADERS lm-media-encode.h)
  list(APPEND LOCAL_HEADERS multi-chat-stage.h)
  list(APPEND LOCAL_SOURCES chat-context-tree.cc)
  list(APPEND LOCAL_HEADERS chat-context-tree.h)
  list(APPEND LOCAL_SOURCES text-to-speech-stage.cc)
  list(APPEND LOCAL_HEADERS text-to-speech-stage.h)
  list(APPEND LOCAL_SOURCES generate-audio-stage.cc)
  list(APPEND LOCAL_HEADERS generate-audio-stage.h)
  list(APPEND LOCAL_SOURCES ace-music-model-config-stage.cc)
  list(APPEND LOCAL_HEADERS ace-music-model-config-stage.h)
  list(APPEND LOCAL_SOURCES audio-separate-stage.cc)
  list(APPEND LOCAL_HEADERS audio-separate-stage.h)
  list(APPEND LOCAL_SOURCES beat-track-stage.cc)
  list(APPEND LOCAL_HEADERS beat-track-stage.h)
  list(APPEND LOCAL_SOURCES latent-upscale-stage.cc)
  list(APPEND LOCAL_HEADERS latent-upscale-stage.h)
  list(APPEND LOCAL_SOURCES model-quantize-stage.cc)
  list(APPEND LOCAL_HEADERS model-quantize-stage.h)
  list(APPEND LOCAL_SOURCES model-eval-stage.cc)
  list(APPEND LOCAL_HEADERS model-eval-stage.h)
  list(APPEND LOCAL_SOURCES model-benchmark-stage.cc gpu-telemetry.mm)
  # The status bar's readings (vpipe/system-monitor.h), once the web UI's.
  list(APPEND LOCAL_SOURCES system-status.cc)
  list(APPEND LOCAL_HEADERS system-status.h)
  # The Apple-native video path (apple-silicon/media).
  list(APPEND LOCAL_SOURCES avf-load-video-stage.cc avf-save-video-stage.cc)
  list(APPEND LOCAL_HEADERS avf-load-video-stage.h avf-save-video-stage.h)
  list(APPEND LOCAL_HEADERS model-benchmark-stage.h gpu-telemetry.h)
  list(APPEND LOCAL_SOURCES visual-qa-stage.cc)
  list(APPEND LOCAL_HEADERS visual-qa-stage.h)
  # CoreML-driven stages
  list(APPEND LOCAL_SOURCES audio-segment-stage.cc)
  list(APPEND LOCAL_HEADERS audio-segment-stage.h)
  list(APPEND LOCAL_SOURCES audio-tagging-stage.cc)
  list(APPEND LOCAL_HEADERS audio-tagging-stage.h ced-audioset-labels.h)
  list(APPEND LOCAL_SOURCES coreml-inference-stage.cc)
  list(APPEND LOCAL_HEADERS coreml-inference-stage.h)
  list(APPEND LOCAL_SOURCES vision/yolo-detection-stage.cc)
  list(APPEND LOCAL_SOURCES vision/depth-estimate-stage.cc
                            vision/depth-pro2-model-config-stage.cc
                            vision/depth-pro2-family.cc
                            vision/depth-anything3-depth-family.cc
                            vision/depth-anything-3-model-config-stage.cc
                            vision/pose-estimate-stage.cc
                            vision/pose-family.cc
                            vision/normal-family.cc
                            vision/normal-estimate-stage.cc
                            vision/segment-family.cc
                            vision/segment-stage.cc
                            vision/pose-record.cc
                            vision/pose-render.cc
                            vision/pose-topdown.cc
                            vision/skeleton-to-video-stage.cc
                            vision/sapiens-pose-model-config-stage.cc
                            vision/rtmw-pose-model-config-stage.cc
                            vision/edge-detect-stage.cc
                            vision/canny-gpu.cc
                            vision/person-reid-stage.cc
                            vision/reid-family.cc
                            vision/reid-gallery.cc
                            vision/shot-detect-stage.cc
                            vision/shot-detect.cc
                            vision/scene-cut.cc
                            vision/camera-motion.cc
                            vision/face-track.cc
                            vision/face-track-stage.cc
                            vision/apple-face-detect.mm
                            vision/face-stitch.cc
                            vision/face-stitch-stage.cc)
  list(APPEND LOCAL_HEADERS vision/yolo-detection-stage.h)
  list(APPEND LOCAL_HEADERS vision/depth-estimate-stage.h
                            vision/depth-pro2-model-config-stage.h
                            vision/depth-anything-3-model-config-stage.h
                            vision/depth-family.h
                            vision/turbo-colormap.h
                            vision/pose-estimate-stage.h
                            vision/pose-family.h
                            vision/normal-family.h
                            vision/normal-estimate-stage.h
                            vision/segment-family.h
                            vision/segment-stage.h
                            vision/pose-record.h
                            vision/pose-render.h
                            vision/pose-topdown.h
                            vision/skeleton-to-video-stage.h
                            vision/sapiens-pose-model-config-stage.h
                            vision/rtmw-pose-model-config-stage.h
                            vision/edge-detect-stage.h
                            vision/canny-gpu.h
                            vision/person-reid-stage.h
                            vision/reid-family.h
                            vision/reid-gallery.h
                            vision/shot-detect-stage.h
                            vision/shot-detect.h
                            vision/scene-cut.h
                            vision/camera-motion.h
                            vision/face-track.h
                            vision/face-track-stage.h
                            vision/apple-face-detect.h
                            vision/face-stitch.h
                            vision/face-stitch-stage.h)
endif()

list(TRANSFORM LOCAL_SOURCES PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/")
list(TRANSFORM LOCAL_HEADERS PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/")
list(APPEND VPIPE_SOURCES ${LOCAL_SOURCES})
list(APPEND VPIPE_HEADERS ${LOCAL_HEADERS})
set(VPIPE_SOURCES ${VPIPE_SOURCES} PARENT_SCOPE)
set(VPIPE_HEADERS ${VPIPE_HEADERS} PARENT_SCOPE)

# Apple Vision's face detector (face-track's fallback) is ARC.
set_source_files_properties(
  "${CMAKE_CURRENT_SOURCE_DIR}/vision/apple-face-detect.mm"
  DIRECTORY ${PROJECT_SOURCE_DIR}
  PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
