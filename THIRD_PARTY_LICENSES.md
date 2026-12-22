# Third-Party Licenses

This project bundles, vendors, and/or statically links the following
third-party software. Each entry below names the component, identifies
the upstream source, and reproduces the copyright statement and the
verbatim license text as required by that component's license.

vpipe itself is licensed under the Apache License, Version 2.0; see the
root `LICENSE` file.

Two groups appear below. The first covers software **redistributed in
binary form inside the macOS application bundle** (`Vpipe Manager.app`)
-- these carry obligations that travel with every copy of the app, and
their license texts also ship inside the bundle under
`Contents/Resources/Licenses`. The second covers source vendored or
linked into vpipe itself.

Building vpipe from source pulls FFmpeg and OpenSSL from the host
system instead, in which case only the second group applies.

---

# Redistributed in the macOS application bundle

## FFmpeg

Bundled as shared libraries in `Contents/Frameworks` when the app is
built with `-DVPIPE_BUNDLE_FFMPEG=ON`. Home page: <https://ffmpeg.org/>.

**License: GNU Lesser General Public License, version 2.1 or later.**

The bundled build is configured `--disable-gpl --disable-nonfree
--disable-version3`, so none of FFmpeg's GPL-licensed components
(libx264, libx265, libpostproc, ...) are compiled in and the whole of
the shipped build is LGPL-2.1-or-later. The exact configuration is in
`apps/macos-app/build-lgpl-ffmpeg.sh`.

### Modifications

The FFmpeg **source is unmodified**. The shipped libraries differ from a
stock build of that source only in their recorded install names, which
`apps/macos-app/bundle-app.sh` rewrites with `install_name_tool` so the
bundle is relocatable.

### Corresponding source

The complete corresponding source for the bundled libraries, together
with the build script above, is published alongside the application
releases. The URL is recorded in `Contents/Resources/Licenses/NOTICE.txt`
in each build, and is configured at build time by
`VPIPE_FFMPEG_SOURCE_URL`.

### Replacing the bundled copy

vpipe loads FFmpeg with `dlopen` and never links against it, so a user
may substitute their own build **without modifying or relinking the
application**: set the FFmpeg library path in the app's Settings, or the
`VPIPE_FFMPEG_DIR` environment variable, to a directory containing their
own `libavcodec.dylib` and companions. That directory is searched before
both the bundled copy and the system install.

### License

The full text is in `apps/macos-app/licenses/LGPL-2.1.txt` and ships as
`Contents/Resources/Licenses/LGPL-2.1.txt`.

---

## LAME (libmp3lame)

Bundled alongside FFmpeg, which uses it for MP3 encoding, when LAME is
present at FFmpeg-build time. Home page: <https://lame.sourceforge.io/>.

**License: GNU Lesser General Public License, version 2.1 or later.**

Unmodified, and subject to the same corresponding-source and
replacement terms as FFmpeg above -- it is loaded only through FFmpeg,
so substituting an FFmpeg build replaces it too.

### License

Full text as for FFmpeg (`LGPL-2.1.txt`); LAME's own summary of its
terms ships as `Contents/Resources/Licenses/LAME.txt`.

---

## OpenSSL

Bundled as `libssl` and `libcrypto` in `Contents/Frameworks`. Used by
`vpipe-web-ui` to serve HTTPS. Home page: <https://www.openssl.org/>.

**License: Apache License, Version 2.0.** Unmodified.

### Copyright notice

> Copyright (c) The OpenSSL Project Authors.

### License

The full text ships as
`Contents/Resources/Licenses/Apache-2.0-OpenSSL.txt`.

---

## Sparkle

Bundled as `Sparkle.framework` when the app is built with
`-DVPIPE_SPARKLE_DIR=...`; it provides application updates. Home page:
<https://github.com/sparkle-project/Sparkle>.

**License: MIT.** Unmodified.

### Copyright notice

> Copyright (c) 2006-2013 Andy Matuschak.
> Copyright (c) 2009-2013 Elgato Systems GmbH.
> Copyright (c) 2011-2014 Kornel Lesinski.
> Copyright (c) 2015-2017 Mayur Pawashe.
> Copyright (c) 2014 C.W. Betts.
> (and further contributors; see the shipped text)

### License

The full text, including the notices for the third-party code Sparkle
itself carries, ships as
`Contents/Resources/Licenses/MIT-Sparkle.txt`.

---

# Vendored or linked into vpipe

---

## LMDB (liblmdb)

The `vpipe` shared library statically links LMDB
(<https://git.openldap.org/openldap/openldap>), vendored as a git
submodule at `extern/lmdb/`. Only the C sources `mdb.c` and `midl.c`
are compiled into `vpipe`; the headers, sources, license, and copyright
notice are preserved unmodified at
`extern/lmdb/libraries/liblmdb/`.

LMDB is distributed under the OpenLDAP Public License, Version 2.8.

### Copyright notice

Reproduced verbatim from `extern/lmdb/libraries/liblmdb/COPYRIGHT`:

> Copyright 2011-2021 Howard Chu, Symas Corp.
> All rights reserved.
>
> Redistribution and use in source and binary forms, with or without
> modification, are permitted only as authorized by the OpenLDAP
> Public License.
>
> A copy of this license is available in the file LICENSE in the
> top-level directory of the distribution or, alternatively, at
> <http://www.OpenLDAP.org/license.html>.
>
> OpenLDAP is a registered trademark of the OpenLDAP Foundation.
>
> Individual files and/or contributed packages may be copyright by
> other parties and/or subject to additional restrictions.
>
> This work also contains materials derived from public sources.
>
> Additional information about OpenLDAP can be obtained at
> <http://www.openldap.org/>.

### License

Reproduced verbatim from `extern/lmdb/libraries/liblmdb/LICENSE`:

> The OpenLDAP Public License
>   Version 2.8, 17 August 2003
>
> Redistribution and use of this software and associated documentation
> ("Software"), with or without modification, are permitted provided
> that the following conditions are met:
>
> 1. Redistributions in source form must retain copyright statements
>    and notices,
>
> 2. Redistributions in binary form must reproduce applicable copyright
>    statements and notices, this list of conditions, and the following
>    disclaimer in the documentation and/or other materials provided
>    with the distribution, and
>
> 3. Redistributions must contain a verbatim copy of this document.
>
> The OpenLDAP Foundation may revise this license from time to time.
> Each revision is distinguished by a version number.  You may use
> this Software under terms of this license revision or under the
> terms of any subsequent revision of the license.
>
> THIS SOFTWARE IS PROVIDED BY THE OPENLDAP FOUNDATION AND ITS
> CONTRIBUTORS ``AS IS'' AND ANY EXPRESSED OR IMPLIED WARRANTIES,
> INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY
> AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED.  IN NO EVENT
> SHALL THE OPENLDAP FOUNDATION, ITS CONTRIBUTORS, OR THE AUTHOR(S)
> OR OWNER(S) OF THE SOFTWARE BE LIABLE FOR ANY DIRECT, INDIRECT,
> INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
> BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
> LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
> CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
> LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
> ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
> POSSIBILITY OF SUCH DAMAGE.
>
> The names of the authors and copyright holders must not be used in
> advertising or otherwise to promote the sale, use or other dealing
> in this Software without specific, written prior permission.  Title
> to copyright in this Software shall at all times remain with copyright
> holders.
>
> OpenLDAP is a registered trademark of the OpenLDAP Foundation.
>
> Copyright 1999-2003 The OpenLDAP Foundation, Redwood City,
> California, USA.  All Rights Reserved.  Permission to copy and
> distribute verbatim copies of this document is granted.

---

## pugixml

The `vpipe` shared library statically links pugixml
(<https://github.com/zeux/pugixml>), vendored as a git submodule at
`extern/pugixml/`. Only `extern/pugixml/src/pugixml.cpp` is compiled
into the `pugixml` static target; the headers, source, and license
are preserved unmodified under `extern/pugixml/`.

pugixml is distributed under the MIT License. The verbatim license
text is preserved at `extern/pugixml/LICENSE.md`.

### Copyright notice

> Copyright (c) 2006-2023 Arseny Kapoulkine

### License

Reproduced verbatim from `extern/pugixml/LICENSE.md`:

> MIT License
>
> Copyright (c) 2006-2023 Arseny Kapoulkine
>
> Permission is hereby granted, free of charge, to any person
> obtaining a copy of this software and associated documentation
> files (the "Software"), to deal in the Software without
> restriction, including without limitation the rights to use,
> copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the
> Software is furnished to do so, subject to the following
> conditions:
>
> The above copyright notice and this permission notice shall be
> included in all copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
> EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES
> OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
> NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
> HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
> WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
> FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
> OTHER DEALINGS IN THE SOFTWARE.

---

## pocketfft

The `vpipe` shared library compiles the header-only pocketfft FFT
library (<https://gitlab.mpcdf.mpg.de/mtr/pocketfft>), vendored at
`3rd-party/pocketfft.h`. It is `#include`d by the audio feature
extractors (`generative-models/shared/whisper-feature-extractor.cc`
and `generative-models/gemma4/gemma4-audio-feature-extractor.cc`) and
inlined into `libvpipe`.

pocketfft is distributed under the BSD 3-Clause License. The verbatim
license text is preserved in the header at `3rd-party/pocketfft.h` and
reproduced below.

### Copyright notice

> Copyright (C) 2010-2022 Max-Planck-Society
> Copyright (C) 2019-2020 Peter Bell
>
> For the odd-sized DCT-IV transforms:
>   Copyright (C) 2003, 2007-14 Matteo Frigo
>   Copyright (C) 2003, 2007-14 Massachusetts Institute of Technology
>
> Authors: Martin Reinecke, Peter Bell

### License

Reproduced verbatim from `3rd-party/pocketfft.h`:

> All rights reserved.
>
> Redistribution and use in source and binary forms, with or without modification,
> are permitted provided that the following conditions are met:
>
> * Redistributions of source code must retain the above copyright notice, this
>   list of conditions and the following disclaimer.
> * Redistributions in binary form must reproduce the above copyright notice, this
>   list of conditions and the following disclaimer in the documentation and/or
>   other materials provided with the distribution.
> * Neither the name of the copyright holder nor the names of its contributors may
>   be used to endorse or promote products derived from this software without
>   specific prior written permission.
>
> THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
> ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
> WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
> DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
> ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
> (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
> LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
> ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
> (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
> SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

---

## xatlas

The `vpipe` shared library compiles xatlas (<https://github.com/jpcy/xatlas>,
commit f700c77), vendored at `3rd-party/xatlas/` with the changes
`3rd-party/xatlas/SOURCE.txt` lists (charts added in batches; candidate
packs run concurrently), into a static
library linked into `libvpipe` (symbols hidden). The generate-mesh stage
uses it to unwrap meshes for texture baking.

xatlas is distributed under the MIT License, reproduced verbatim below from
`3rd-party/xatlas/LICENSE`.

### License

> MIT License
>
> Copyright (c) 2018-2020 Jonathan Young
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.

## meshoptimizer

The `vpipe` shared library compiles meshoptimizer's simplifier
(<https://github.com/zeux/meshoptimizer>, v0.24: `simplifier.cpp`,
`indexgenerator.cpp`, `allocator.cpp` and `meshoptimizer.h`), vendored
unmodified at `3rd-party/meshoptimizer/`, into the same static library. The
generate-mesh stage uses it to simplify meshes.

meshoptimizer is distributed under the MIT License, reproduced verbatim
below from `3rd-party/meshoptimizer/LICENSE.md`.

### License

> MIT License
>
> Copyright (c) 2016-2025 Arseny Kapoulkine
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.

## nanobind

The Python extension module `_vpipe` (built under `python/`) statically
links nanobind (<https://github.com/wjakob/nanobind>), vendored as a
git submodule at `extern/nanobind/` and compiled with `NB_STATIC`.
nanobind is linked only into the Python extension module, not into
`libvpipe` or the `vpipe` executables.

nanobind is distributed under the BSD 3-Clause License. The verbatim
license text is reproduced below from `extern/nanobind/LICENSE`.

### Copyright notice

> Copyright (c) 2022 Wenzel Jakob

### License

Reproduced verbatim from `extern/nanobind/LICENSE`:

> Copyright (c) 2022 Wenzel Jakob <wenzel.jakob@epfl.ch>, All rights reserved.
>
> Redistribution and use in source and binary forms, with or without
> modification, are permitted provided that the following conditions are met:
>
> 1. Redistributions of source code must retain the above copyright notice, this
>    list of conditions and the following disclaimer.
>
> 2. Redistributions in binary form must reproduce the above copyright notice,
>    this list of conditions and the following disclaimer in the documentation
>    and/or other materials provided with the distribution.
>
> 3. Neither the name of the copyright holder nor the names of its contributors
>    may be used to endorse or promote products derived from this software
>    without specific prior written permission.
>
> THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
> ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
> WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
> DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
> FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
> DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
> SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
> CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
> OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
> OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

---

## metal-cpp (Foundation headers)

When `vpipe` is built on Apple platforms with `VPIPE_BUILD_APPLE_SILICON`
enabled (the default on Apple), it consumes the `Foundation/` headers
from metal-cpp (<https://github.com/bkaradzic/metal-cpp>), vendored as
a git submodule at `extern/metal-cpp/`. The headers are pulled in by
the CoreML C++ wrapper under `apple-silicon/coreml/coreml-cpp/` and
inlined into `libvpipe`.

metal-cpp is distributed under the Apache License, Version 2.0 — the
same license as vpipe itself. The full verbatim text is in the root
`LICENSE` file; an upstream copy is also preserved at
`extern/metal-cpp/LICENSE.txt` when the submodule is checked out.

### Copyright notice

> Copyright 2020-2024 Apple Inc.

---

## MLX (vendored Metal kernels)

`vpipe` does not link the MLX library; it vendors only a small set of
MLX's Metal kernel headers (<https://github.com/ml-explore/mlx>) — the
"steel" GEMM / attention templates and their supporting helpers — under
`gpu-kernels/metal/vendored/mlx/`. Those headers are `#include`d by
vpipe's own `.metal` kernel sources and compiled into the embedded
metallibs shipped in `libvpipe`. No other MLX code is present or
compiled. A few of vpipe's own kernels follow MLX kernel designs without
including them (the int8 per-token GEMM's K loop, in
`gpu-kernels/metal/gemm/dense_gemm_mma.metal`, is the loop of MLX's
steel `gemm_nax`); the same notice covers them.

MLX is distributed under the MIT License. The vendored headers carry
`Copyright © 2023-2025 Apple Inc.`; the verbatim license text is
reproduced below.

### Copyright notice

> Copyright © 2023-2025 Apple Inc.

### License

Reproduced verbatim from MLX's `LICENSE`:

> MIT License
>
> Copyright © 2023 Apple Inc.
>
> Permission is hereby granted, free of charge, to any person
> obtaining a copy of this software and associated documentation
> files (the "Software"), to deal in the Software without
> restriction, including without limitation the rights to use, copy,
> modify, merge, publish, distribute, sublicense, and/or sell copies
> of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be
> included in all copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
> EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
> MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
> NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS
> BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN
> ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
> CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.

---

## ByteTrack

The `byte-track` stage at `stages/byte-track-stage.{h,cc}` is a
derivative work of ByteTrack
(<https://github.com/FoundationVision/ByteTrack>), specifically the
reference C++ deployment at `deploy/ncnn/cpp/`. The tracker
algorithm, `STrack` bookkeeping, and the dense Jonker-Volgenant
linear-assignment solver (`lapjv_internal_` and helpers) are ported
into the stage's translation unit. The reference's Eigen-backed
8-dimensional Kalman filter and OpenCV bbox primitives are
re-implemented inline with `std::array` arithmetic so vpipe does
not take a dependency on Eigen or OpenCV.

ByteTrack is distributed under the MIT License.

### Copyright notice

> Copyright (c) 2021 Yifu Zhang

### License

Reproduced verbatim from
<https://github.com/FoundationVision/ByteTrack/blob/main/LICENSE>:

> MIT License
>
> Copyright (c) 2021 Yifu Zhang
>
> Permission is hereby granted, free of charge, to any person
> obtaining a copy of this software and associated documentation
> files (the "Software"), to deal in the Software without
> restriction, including without limitation the rights to use,
> copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the
> Software is furnished to do so, subject to the following
> conditions:
>
> The above copyright notice and this permission notice shall be
> included in all copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
> EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES
> OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
> NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
> HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
> WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
> FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
> OTHER DEALINGS IN THE SOFTWARE.

## ggml (quantization lookup tables)

`vpipe` reads llama.cpp's GGUF checkpoints. The codebooks of ggml's IQ
quantization formats (IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL / IQ4_XS: the
`iq2s_grid`, `iq3xxs_grid`, `iq3s_grid`, `ksigns_iq2xs`, `kmask_iq2xs`
and `kvalues_iq4nl` tables of ggml's `ggml-common.h`,
<https://github.com/ggml-org/llama.cpp>) are reproduced in
`generative-models/shared/ggml-iq-tables.inc` and compiled into
`libvpipe`. The block decoders beside them
(`generative-models/shared/ggml-blocks.cc`) follow ggml's
`dequantize_row_*` functions.

ggml is distributed under the MIT License.

### Copyright notice

> Copyright (c) 2023-2026 The ggml authors

### License

Reproduced verbatim from llama.cpp's `LICENSE`:

> MIT License
>
> Copyright (c) 2023-2026 The ggml authors
>
> Permission is hereby granted, free of charge, to any person obtaining a
> copy of this software and associated documentation files (the
> "Software"), to deal in the Software without restriction, including
> without limitation the rights to use, copy, modify, merge, publish,
> distribute, sublicense, and/or sell copies of the Software, and to
> permit persons to whom the Software is furnished to do so, subject to
> the following conditions:
>
> The above copyright notice and this permission notice shall be included
> in all copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
> OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
> MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
> IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
> CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
> TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
> SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## Turbo colour map

The `depth-estimate` stage colours inverse depth with Google's Turbo colour
map (<https://research.google/blog/turbo-an-improved-rainbow-colormap-for-visualization/>),
sampled at 256 points as matplotlib's `turbo` colormap does and stored
as bytes in `stages/vision/turbo-colormap.h`, compiled into `libvpipe`.

Turbo is distributed under the Apache License, Version 2.0 -- the
license vpipe itself is under; its text is the root `LICENSE` file.

### Copyright notice

> Copyright 2019 Google LLC.
>
> Licensed under the Apache License, Version 2.0 (the "License");
> you may not use this file except in compliance with the License.
> You may obtain a copy of the License at
>
>     http://www.apache.org/licenses/LICENSE-2.0
>
> Unless required by applicable law or agreed to in writing, software
> distributed under the License is distributed on an "AS IS" BASIS,
> WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
> implied. See the License for the specific language governing
> permissions and limitations under the License.

---

## Sapiens keypoint tables

The `pose-estimate` stage names, links, colours and mirrors the keypoints
of Sapiens' three skeletons (Goliath's 308, COCO-WholeBody's 133, COCO's
17) from tables in `generative-models/pose/pose-skeletons.inc`, compiled
into `libvpipe`. The tables are generated from the dataset metainfo
files of the Sapiens repository (<https://github.com/facebookresearch/sapiens>,
`pose/configs/_base_/datasets/{goliath,coco_wholebody,coco}.py`): the
keypoint names and order, the skeleton's links, their drawing colours
and each keypoint's mirror. They are the order in which the Sapiens
checkpoints emit their heatmaps, which any reader of those checkpoints
must follow. The COCO and COCO-WholeBody layouts are those of the COCO
(<https://cocodataset.org>) and COCO-WholeBody datasets as also
published by MMPose (Apache License 2.0).

### Copyright notice

> Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
>
> This source code is licensed under the license found in the LICENSE
> file in the root directory of this source tree (Creative Commons
> Attribution-NonCommercial 4.0 International).

---

## OpenCV drawing primitives

`stages/vision/pose-render.cc` (compiled into `libvpipe`) restates
OpenCV's drawing routines from `modules/imgproc/src/drawing.cpp`
(<https://github.com/opencv/opencv>): the sine table, `ellipse2Poly`,
`clipLine`, the 8-connected line iterator, `FillConvexPoly`, the midpoint
`Circle` and the thick line with its round caps, so that a skeleton drawn
here is, pixel for pixel, the one OpenCV draws. OpenCV 4.5 and later are
distributed under the Apache License 2.0; the file carries the Intel
notice below.

### Copyright notice

> Copyright (C) 2000, Intel Corporation, all rights reserved.
> Third party copyrights are property of their respective owners.
>
> Redistribution and use in source and binary forms, with or without
> modification, are permitted provided that the following conditions are
> met:
>
>   * Redistribution's of source code must retain the above copyright
>     notice, this list of conditions and the following disclaimer.
>
>   * Redistribution's in binary form must reproduce the above copyright
>     notice, this list of conditions and the following disclaimer in the
>     documentation and/or other materials provided with the
>     distribution.
>
>   * The name of Intel Corporation may not be used to endorse or promote
>     products derived from this software without specific prior written
>     permission.
>
> This software is provided by the copyright holders and contributors "as
> is" and any express or implied warranties, including, but not limited
> to, the implied warranties of merchantability and fitness for a
> particular purpose are disclaimed. In no event shall the Intel
> Corporation or contributors be liable for any direct, indirect,
> incidental, special, exemplary, or consequential damages (including,
> but not limited to, procurement of substitute goods or services; loss
> of use, data, or profits; or business interruption) however caused and
> on any theory of liability, whether in contract, strict liability, or
> tort (including negligence or otherwise) arising in any way out of the
> use of this software, even if advised of the possibility of such
> damage.

---

## DWPose / OpenPose drawing

The `openpose` style of `skeleton-to-video` and `pose-estimate`'s overlay
(`stages/vision/pose-render.cc`) and the `openpose` / `openpose_wholebody`
keypoint tables (`generative-models/pose/openpose-skeletons.inc`, generated
by `tools/gen_openpose_skeletons.py`) follow the drawing of DWPose's
ControlNet annotator (<https://github.com/IDEA-Research/DWPose>,
<https://github.com/lllyasviel/ControlNet-v1-1-nightly>) as VideoX-Fun
(<https://github.com/aigc-apps/VideoX-Fun>) uses it: OpenPose's 18 body
keypoints and 17 limbs, their colours, the 134-keypoint whole-body order
with the neck made from the shoulders, the hand edges' colours, the sizes
and the drawing order. These projects are licensed under the Apache
License 2.0.

---

## MMPose (RTMW) and OpenCV's affine warp

`generative-models/rtmw/` and `gpu-kernels/metal/ops/rtmw.metal` (compiled
into `libvpipe`) run OpenMMLab's RTMW whole-body pose model as MMPose
defines it (<https://github.com/open-mmlab/mmpose>): the CSPNeXt backbone
and its PAFPN neck, the RTMW head's gated attention unit and SimCC
classifiers, the flip test (`flip_vectors`) and the SimCC decode, restated
from MMPose's source and its published configurations. MMPose and the RTMW
weights are licensed under the Apache License 2.0.

The person crop (`stages/vision/pose-topdown.cc`, and the warp in
`rtmw.metal`) restates OpenCV's `getAffineTransform` (its LU solve) and
the bilinear `warpAffine` of `modules/imgproc/src/imgwarp.cpp`
(<https://github.com/opencv/opencv>), so a crop is byte for byte the one
OpenCV makes. OpenCV 4.5 and later are distributed under the Apache
License 2.0.

### Copyright notice

> Copyright 2018-2023 OpenMMLab. All rights reserved.
>
> Licensed under the Apache License, Version 2.0 (the "License"); you may
> not use this file except in compliance with the License. You may obtain
> a copy of the License at <http://www.apache.org/licenses/LICENSE-2.0>.
>
> Unless required by applicable law or agreed to in writing, software
> distributed under the License is distributed on an "AS IS" BASIS,
> WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
> implied. See the License for the specific language governing
> permissions and limitations under the License.
