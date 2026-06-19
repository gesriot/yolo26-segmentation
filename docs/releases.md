# Binary releases

The workflow in `.github/workflows/release.yml` builds OpenCV 5 from the pinned
source commit, exports the official YOLO26n checkpoint through a uv-locked
Ultralytics environment, tests both implementations and publishes four ZIP
archives. The model is exported once and shared by both platform jobs. Each
platform builds OpenCV once; that installation is shared by its C++ and Rust
builds.

## Create v0.9.0

Commit the release changes, then create and push the tag:

```bash
git tag -a v0.9.0 -m "v0.9.0"
git push origin v0.9.0
```

The tag push starts the workflow and creates the GitHub release after all four
archives pass their packaged-runtime smoke tests. A failed platform build does
not create a partial release.

The workflow can also be run manually with an existing tag. It checks out that
tag rather than the selected branch and refuses to create an untagged release.
Re-running a successful release replaces the four ZIP assets in place.

## Archive contents

Every archive has one top-level directory containing:

- `yolo26-seg` or `yolo26-seg.exe`;
- the OpenCV 5 dynamic libraries required by the executable;
- `models/yolo26n-seg.onnx` and its provenance metadata;
- `classes/coco80.txt`;
- `sample/bus.jpg`;
- project, OpenCV, third-party and Ultralytics AGPL-3.0 licenses;
- `SHA256SUMS.txt` and a short usage guide.

Windows packages additionally include the x64 MSVC runtime DLLs. macOS
executables use `@executable_path` for bundled OpenCV libraries and are ad-hoc
signed after their release rpath is installed.

Both packaging scripts extract their final ZIP, verify that the executable and
model survived archiving, then run an end-to-end inference using only files from
that extracted archive. The publish job independently checks all four ZIP file
lists for the expected executable and model before updating GitHub Releases.

## Model export and license

The exporter is `scripts/export_yolo26n.py`, with a universal uv lock file next
to it. It uses Ultralytics `8.4.71`, the official `yolo26n-seg.pt` checkpoint,
static 640×640 input, ONNX simplification and CPU-only PyTorch on Linux/Windows.
Run it locally with:

```bash
uv run --script --locked scripts/export_yolo26n.py --output-dir /tmp/yolo26-model
```

The script verifies the source checkpoint and upstream license checksums. It
writes the ONNX checksum and exact exporter versions into `MODEL_INFO.md`. The
volatile Ultralytics export timestamp is removed so repeated exports with the
locked environment are byte-reproducible.
The repository code remains MIT licensed; the bundled Ultralytics model is a
separately licensed AGPL-3.0 component unless covered by an Ultralytics
Enterprise License.

## Windows runner

`scripts/build_ci_windows.ps1` is intentionally separate from local setup. It
uses the complete LLVM/Clang toolchain already present on `windows-latest`,
checks that Clang is new enough for the Rust OpenCV binding generator, and then
calls the reproducible Windows build. It neither installs a second LLVM copy nor
contains workstation-specific drive handling.
