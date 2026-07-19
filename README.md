# YOLO26 segmentation with OpenCV

Cross-platform image segmentation with independent C++ and Rust implementations,
built on OpenCV 5 and the YOLO26 segmentation models. Both pipelines are
implemented and produce identical detections on the same model and image.

See [Plan.md](Plan.md) for the implementation roadmap.
The verified macOS dependency build is documented in
[`docs/opencv-macos.md`](docs/opencv-macos.md).
The Windows build is documented in
[`docs/opencv-windows.md`](docs/opencv-windows.md).

## Release archives

Pushing a version tag (the first one is `v0.9.0`) runs the release workflow on
`macos-15` and `windows-latest`. GitHub Releases receives exactly four archives:

- `yolo26-seg-v0.9.0-cpp-macos-15.zip`;
- `yolo26-seg-v0.9.0-rust-macos-15.zip`;
- `yolo26-seg-v0.9.0-cpp-windows-latest.zip`;
- `yolo26-seg-v0.9.0-rust-windows-latest.zip`.

Each archive contains its CLI, the OpenCV 5 runtime built by GitHub Actions,
the exported `yolo26n-seg.onnx` model, the COCO class list, a sample image and
component licenses. Windows archives also contain the MSVC runtime. The project
code is MIT licensed; the bundled Ultralytics model is AGPL-3.0. See
[`docs/releases.md`](docs/releases.md) for the release procedure and archive
layout.

## Current layout

- `cpp/` – the C++ library, CLI and tests.
- `rust/` – the Rust workspace, library and CLI.
- `shared/` – model contracts, class lists, schemas and shared test fixtures.
- `scripts/` – reproducible dependency and build scripts.
- `third_party/opencv/` – ignored, project-local OpenCV source/build/install trees.

## Build OpenCV on macOS

```bash
bash scripts/build_opencv_macos.sh
```

The installation prefix is `third_party/opencv/5.0.0-alpha/install`. Nothing is
installed into `/usr/local` or the Homebrew prefix.

## Build and verify the C++ toolchain

```bash
cmake --preset macos-release
cmake --build --preset macos-release
ctest --preset macos-release
```

## Run the YOLO26 pipeline (C++)

```bash
build/macos-release/cpp/yolo26-seg \
  --model models/yolo26/yolo26s-seg.onnx \
  --input shared/testdata/bus.jpg \
  --classes shared/classes/coco80.txt \
  --output outputs/yolo26/bus.png \
  --json outputs/yolo26/bus.json
```

Any of the `n`, `s`, `m`, `l`, `x` models work through the same decoder. The
local ONNX models are intentionally ignored by Git; when they are present,
`ctest --preset macos-release` runs the `n`, `s` and `m` end-to-end tests. The
`--classes` file is optional – without it, JSON class names are left empty and
the rendered labels fall back to `class-<id>`.

Both CLIs select the inference engine with `--engine ort|opencv` (default
`ort`). On Windows the C++ build links the pinned ONNX Runtime release fetched
by `scripts/get_onnxruntime_windows.ps1` into `third_party/onnxruntime/`; when
it is absent, the C++ project builds with the OpenCV DNN engine only. ONNX
Runtime runs these models roughly 2-3x faster than the OpenCV DNN classic
engine on CPU, and the C++ and Rust ORT results are identical.

## Build and run the Rust implementation

The Rust crates use the `opencv` crate against the same OpenCV install. Because
that install is project-local, `scripts/cargo_opencv.sh` sets the environment
(pkg-config path, libclang and the runtime library path) before running any
cargo command:

```bash
cd rust
../scripts/cargo_opencv.sh cargo build --release
../scripts/cargo_opencv.sh cargo run --release -p yolo-seg-cli -- \
  --model ../models/yolo26/yolo26s-seg.onnx \
  --input ../shared/testdata/bus.jpg \
  --classes ../shared/classes/coco80.txt \
  --output ../outputs/yolo26-rust/bus.png \
  --json ../outputs/yolo26-rust/bus.json
```

The CLI accepts the same arguments as the C++ one and emits the same JSON schema
(`implementation: "yolo26-rust"`). On the same model and image the C++ and Rust
detections are identical.

The Rust CLI additionally selects the inference engine with
`--engine ort|opencv` (default `ort`): ONNX Runtime (statically linked through
the `ort` crate) runs the same model roughly 2.5-3x faster than the OpenCV DNN
classic engine on CPU, with identical boxes and masks.

## Build and verify everything on Windows

Open an ordinary PowerShell terminal from the repository root and run:

```powershell
.\scripts\build_windows.ps1
```

The script locates and activates the MSVC x64 environment, builds the pinned
OpenCV 5 snapshot into `third_party/opencv/5.0.0-alpha/install`, builds both
implementations, runs CTest and Cargo tests, and (when a local ONNX model is
present) compares the C++ and Rust end-to-end detections. OpenCV is not installed
globally. See [`docs/opencv-windows.md`](docs/opencv-windows.md) for prerequisites,
individual commands and troubleshooting.
