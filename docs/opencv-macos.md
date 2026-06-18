# OpenCV source build on macOS

## Pinned baseline

- OpenCV tag: `5.0.0-alpha`
- Peeled tag commit: `616fd509478bce17749cbc94852a1cc50d1e8f06`
- Host: macOS arm64
- Build type: Release
- Library type: shared (`.dylib`)
- Install prefix: `third_party/opencv/5.0.0-alpha/install`

This snapshot is pinned because it is the OpenCV 5 version supported by the
Rust `opencv` crate, so a single OpenCV build serves both implementations.

The build is configured by `scripts/build_opencv_macos.sh` with:

- modules: `core`, `imgproc`, `imgcodecs`, `dnn`, `highgui`, `videoio`;
- video capture: AVFoundation;
- bundled Protobuf and image codecs;
- OpenCL: disabled for a deterministic CPU baseline;
- FFmpeg, GStreamer, IPP, OpenEXR, OpenJPEG, TIFF and WebP: disabled;
- Python, Java, tests, examples and applications: disabled.

## Prerequisites

Install Apple Command Line Tools and the three build utilities:

```bash
xcode-select --install
brew install cmake ninja pkg-config
```

## Build and install

From the repository root:

```bash
bash scripts/build_opencv_macos.sh
```

The script verifies the source commit before configuring. It is safe to rerun:
Ninja only rebuilds work invalidated by changed inputs.

## Verify C++ discovery and runtime loading

```bash
cmake --preset macos-release
cmake --build --preset macos-release
ctest --preset macos-release
```

The smoke test exercises matrix allocation, resize, PNG encoding and discovery
of the OpenCV DNN CPU target. This checks compile, link and runtime dylib lookup.

## Use from another CMake invocation

```bash
cmake -S . -B build/custom \
  -DOpenCV_DIR="$PWD/third_party/opencv/5.0.0-alpha/install/lib/cmake/opencv5"
```

## Clean rebuild

The following generated directories may be removed independently:

- `third_party/opencv/5.0.0-alpha/build` – reconfigure and recompile while retaining source;
- `third_party/opencv/5.0.0-alpha/install` – reinstall from an existing build;
- `third_party/opencv/5.0.0-alpha/src` – force a fresh source checkout.

They are all ignored by Git. Do not remove `third_party/opencv/README.md`.
