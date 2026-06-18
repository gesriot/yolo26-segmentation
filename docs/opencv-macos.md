# OpenCV source build on macOS

## Pinned baseline

- OpenCV tag: `5.0.0`
- Peeled tag commit: `40738fb16ceddb5fb3fea747585f7ce6abb0605b`
- Host: macOS arm64
- Build type: Release
- Library type: shared (`.dylib`)
- Install prefix: `third_party/opencv/5.0.0/install`

The build is configured by `scripts/build_opencv_macos.sh` with:

- modules: `core`, `imgproc`, `imgcodecs`, `dnn`, `highgui`, `videoio`;
- video capture: AVFoundation;
- bundled Protobuf;
- OpenCL: disabled for a deterministic CPU baseline;
- FFmpeg and GStreamer: disabled;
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
  -DOpenCV_DIR="$PWD/third_party/opencv/5.0.0/install/lib/cmake/opencv5"
```

## Clean rebuild

The following generated directories may be removed independently:

- `third_party/opencv/5.0.0/build` — reconfigure and recompile while retaining source;
- `third_party/opencv/5.0.0/install` — reinstall from an existing build;
- `third_party/opencv/5.0.0/src` — force a fresh source checkout.

They are all ignored by Git. Do not remove `third_party/opencv/README.md`.
