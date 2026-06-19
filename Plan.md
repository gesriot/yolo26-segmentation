# Implementation plan

This document is the working map for the repository. Keep it current when a
decision changes, a milestone is completed, or a new risk is discovered.

## 1. Goal

Build a maintainable, reproducible image-segmentation project that:

- runs the same segmentation workflow from C++ and Rust;
- uses OpenCV 5 for image operations and the DNN inference backend;
- develops primarily on macOS and also builds and runs on Windows;
- supports the YOLO26 segmentation export for every model size that shares the
  YOLO26 segmentation tensor contract (`n`, `s`, `m`, `l`, `x`);
- keeps model-family-specific decoding explicit instead of accumulating one
  fragile decoder full of shape guesses.

## 2. Non-goals

- CUDA, Core ML, DirectML, TensorRT and other accelerated backends.
- Training models in this repository. The smallest official checkpoint is
  exported reproducibly for self-contained release archives.
- A desktop GUI.
- Video and camera streaming before single-image parity is established.
- A custom C ABI between our C++ and Rust implementations.
- Supporting historical YOLO releases.

## 3. Architectural decisions

### 3.1 Two independent implementations

C++ and Rust implement the same pipeline and public data contract. Rust uses
the `opencv` crate to call OpenCV directly; it does not wrap our C++ library.
This gives both implementations real value and avoids passing `cv::Mat` across
an unstable C++ ABI boundary.

### 3.2 OpenCV has a narrow boundary

OpenCV provides:

- image decoding and encoding;
- resize, padding, color conversion and drawing;
- tensor construction;
- ONNX inference through `dnn::Net`;
- matrix operations required for mask reconstruction.

Inference is accessed through an internal backend interface. This lets us add
ONNX Runtime later without rewriting preprocessing, decoding or the CLI.

### 3.3 Model-family adapters

The application pipeline is model-independent, but output decoding is not. The
explicit `Yolo26SegmentationDecoder` owns YOLO26 output decoding. Different sizes
inside the family work through tensor dimensions and model metadata rather than
separate code paths. Class count, input dimensions, mask coefficient count and
output layer names must not be hard-coded globally.

### 3.4 Common observable contract

Both CLIs accept equivalent arguments and emit the same versioned JSON. The
current C++ CLI:

```text
yolo26-seg \
  --model models/yolo26/yolo26<size>-seg.onnx \
  --input shared/testdata/bus.jpg \
  --classes shared/classes/coco80.txt \
  --output outputs/result.png \
  --json outputs/result.json
```

The result contract includes image size, model identity, class ID, optional
class name, confidence, bounding box and a deterministic mask representation
(`mask_pixels`). Timing is diagnostic and excluded from golden comparisons. A
versioned `--config` profile replaces the loose flags in M2.

## 4. Repository layout

```text
.
├── cpp/
│   ├── app/                   # C++ CLIs (yolo26-seg, model-inspect, smoke)
│   ├── include/yolo_seg/      # public C++ headers
│   ├── src/                   # C++ implementation
│   └── tests/                 # unit and integration tests
├── rust/
│   └── crates/
│       ├── yolo-seg/          # Rust library
│       └── yolo-seg-cli/      # Rust CLI
├── shared/
│   ├── classes/               # class-name lists
│   ├── config/                # model profiles
│   ├── schemas/               # versioned JSON schemas
│   └── testdata/              # licensed fixtures and expected results
├── models/                    # local ignored model binaries + instructions
├── scripts/                   # reproducible developer scripts
└── third_party/opencv/5.0.0-alpha/
    ├── src/                   # ignored OpenCV checkout
    ├── build/                 # ignored OpenCV build tree
    └── install/               # ignored project-local installation
```

## 5. Pipeline boundaries

The C++ and Rust libraries use the same conceptual components:

1. `ModelSpec` – validated model/profile metadata.
2. `ImagePreprocessor` – letterbox plus reversible coordinate transform.
3. `InferenceBackend` – model loading, inputs, forward pass and raw tensors.
4. `SegmentationDecoder` – boxes, scores, class IDs and masks.
5. `SegmentationResult` – domain result independent of UI.
6. `Renderer` – optional visualization and image output.
7. CLI – arguments, filesystem I/O, logging and process exit codes only.

Errors use descriptive exceptions/results. An empty detection list is a valid
successful result and must never be reported as an inference failure.

## 6. Dependency strategy

### OpenCV

OpenCV is pinned to `5.0.0-alpha` at peeled tag commit
`616fd509478bce17749cbc94852a1cc50d1e8f06` (the OpenCV 5 snapshot supported by
the Rust `opencv` crate). It is installed inside
`third_party/opencv/5.0.0-alpha/install`. The checkout, build tree and installation
are generated and ignored by Git. `scripts/build_opencv_macos.sh` pins the tag
and options. C++ locates it through `OpenCV_DIR`; Rust is pointed at the same
installation so both languages exercise one binary build.

Modules:

- `core`, `imgproc`, `imgcodecs`, `dnn` – required;
- `highgui`, `videoio` – built now to avoid rebuilding OpenCV when GUI/video are
  introduced.

The baseline is Release, shared libraries, native architecture and CPU DNN.
Tests, examples, Java and Python bindings are disabled.

### C++

- C++20.
- Modern target-based CMake.
- Ninja for local macOS builds.
- No absolute include or library paths in committed CMake files.
- A small test framework will be selected when the first unit tests are added.

### Rust

- Cargo workspace with separate library and CLI crates.
- `opencv` crate pinned after a compatibility spike against OpenCV 5.0.0-alpha.
- Rust toolchain pinned in `rust-toolchain.toml` when implementation begins.
- Domain data remains owned Rust data; OpenCV matrices stay internal.

## 7. Milestones

### M0 – Repository and OpenCV 5 foundation (complete)

- [x] Create the target repository layout.
- [x] Choose a project-local OpenCV installation prefix.
- [x] Pin OpenCV 5.0.0-alpha and encode the macOS build in a script.
- [x] Build and install OpenCV 5.0.0-alpha on the development Mac.
- [x] Run a minimal link/runtime smoke test.

Exit criteria: a tiny C++ executable links to the project-local OpenCV 5 and
prints the expected version on macOS.

### M1 – YOLO26 C++ adapter (complete)

- [x] Pin the Ultralytics/export toolchain and exact export command.
- [x] Inspect YOLO26 segmentation input/output tensors in OpenCV DNN.
- [x] Document the tensor contract.
- [x] Implement `Yolo26SegmentationDecoder`.
- [x] Verify the available model sizes use the same adapter.
- [x] Ensure class count and model size are data, not compile-time constants.
- [x] Add the C++ CLI (`yolo26-seg`) with rendered image and JSON output.

Exit criteria: one decoder runs the YOLO26 segmentation family sizes without
size-specific branches and produces stable fixtures.

YOLO26 tensor contract (OpenCV 5.0.0-alpha DNN, 640×640 input), verified for all five
published sizes `n`, `s`, `m`, `l`, `x`:

- `output0`: `[1, 300, 38]` – end-to-end / NMS-free detections. Each row is
  `[x1, y1, x2, y2, confidence, class_id, mask_coeff_0 … mask_coeff_31]` in the
  letterboxed 640×640 space, already deduplicated and sorted by confidence.
- `output1`: `[1, 32, 160, 160]` – mask prototypes.

The decoder therefore only filters by `confidence_threshold` and performs no
NMS. Class count is read from the class list file, not hard-coded; box/mask
geometry is derived from tensor dimensions. The adapter lives in
`cpp/src/yolo26_segmentation.cpp`, driven by `cpp/app/yolo26_main.cpp`. The build
preset enables the `yolo26{s,m}-seg-bus` end-to-end ctests when the models exist.

### M2 – Shared contract and tests

- [ ] Version the model-profile schema.
- [ ] Version the inference-result schema.
- [ ] Add unit tests for letterbox dimensions and inverse coordinates.
- [ ] Add decoder fixtures for scores and mask prototypes.
- [ ] Add end-to-end golden JSON comparison for YOLO26.
- [ ] Define numerical tolerances explicitly.

Exit criteria: regressions in boxes, confidence, classes or masks fail tests
without requiring visual inspection.

### M3 – Rust implementation (complete)

- [x] Verify `opencv` crate generation/linking against our OpenCV install.
- [x] Create the Rust library and CLI crates.
- [x] Implement configuration/domain types and JSON schema compatibility.
- [x] Implement preprocessing (letterbox) matching C++.
- [x] Implement the OpenCV DNN backend.
- [x] Implement YOLO26 decoding and masks.
- [x] Implement rendering and the common CLI arguments.
- [x] Compare C++ and Rust results.
- [ ] Add Rust unit tests and a shared golden fixture (folded into M2).

Exit criteria: both CLIs accept the same model/input and agree within the shared
tolerances. **Met and exceeded**: on `yolo26s-seg` + `bus.jpg` the C++ and Rust
JSON detections are byte-identical (same confidences to 6 d.p., boxes and
`mask_pixels`); only the `implementation` field differs.

The `opencv` crate (0.98) only supports OpenCV 5 at the `5.0.0-alpha` snapshot,
not the `5.0.0` release, so the shared OpenCV is pinned to `5.0.0-alpha` and one
build serves both languages. Because the install is project-local, all cargo
commands run through `scripts/cargo_opencv.sh`, which sets `PKG_CONFIG_PATH`,
`OPENCV_PACKAGE_NAME=opencv5`, `LIBCLANG_PATH` and the runtime library path. The
Rust crates live in `rust/crates/{yolo-seg,yolo-seg-cli}`; the CLI binary is
`yolo26-seg`.

### M4 – Windows and CI

- [x] Add a pinned Windows OpenCV 5 source build using MSVC and CMake.
- [x] Decide dynamic-library packaging and runtime DLL discovery.
- [x] Add macOS C++ build/test CI.
- [x] Add Windows C++ build/test CI.
- [x] Add Rust build/test jobs for both systems.
- [ ] Cache OpenCV builds by version/options/toolchain.
- [x] Run cross-language fixture comparison in CI using the bundled YOLO26n
      release model.

Exit criteria: clean macOS and Windows runners build both implementations with
documented commands.

### M5 – Packaging and performance

- [x] Define release artifact layouts for macOS and Windows.
- [ ] Add warm-up and repeatable performance measurements.
- [ ] Profile preprocessing, inference, mask reconstruction and rendering.
- [ ] Evaluate optional accelerated inference backends based on measurements.

## 8. Test strategy

Three levels are required:

1. Pure/unit tests for geometry, tensor indexing, sigmoid and thresholds.
2. Decoder contract tests using small stored raw-tensor fixtures.
3. End-to-end tests using an ONNX model and licensed image.

C++ and Rust share fixture inputs and expected JSON. Mask comparison uses
pixel mismatch count/ratio rather than a compressed image byte comparison.
Detection ordering is normalized before comparison.

## 9. Known risks and checkpoints

- OpenCV DNN may not support every operator emitted by the newest YOLO26
  exporter. Check this before extending the decoder.
- ONNX output layout can change with exporter options. The exact export command
  and tool versions are part of the model contract.
- Rust OpenCV binding generation is sensitive to Clang and OpenCV versions.
  Prove the binding with a tiny program before writing the Rust pipeline.
- Dynamic-library discovery differs on macOS and Windows. Keep install and
  packaging tests separate from compile/link tests.
- A custom model may have a different class list from COCO. Treat class names
  as profile data and validate count against tensor dimensions.
- Model binaries remain ignored by Git. CI exports YOLO26n once and transfers it
  as a short-lived workflow artifact before embedding it in release ZIP files.

## 10. Immediate next actions

1. Version the shared model-profile and result schemas from the YOLO26 output.
2. Add C++ unit tests for letterbox geometry and decoder fixtures, plus a
   YOLO26 end-to-end golden comparison.
3. Retain the `v0.9.0` workflow on GitHub-hosted macOS and Windows runners and
   keep the four packaged-runtime smoke tests as release gates.
