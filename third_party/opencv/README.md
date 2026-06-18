# Project-local OpenCV

Run `bash scripts/build_opencv_macos.sh` from the repository root.

The script creates a version-scoped tree here (currently `5.0.0/`) with three
ignored directories:

- `5.0.0/src/` — pinned OpenCV checkout;
- `5.0.0/build/` — CMake/Ninja build tree;
- `5.0.0/install/` — installation consumed by both C++ and Rust.

Do not commit generated OpenCV sources or binaries.
