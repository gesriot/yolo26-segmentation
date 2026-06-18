# Project-local OpenCV

Run one of these commands from the repository root:

```text
bash scripts/build_opencv_macos.sh
.\scripts\build_opencv_windows.ps1
```

The script creates a version-scoped tree here (currently `5.0.0-alpha/`) with three
ignored directories:

- `5.0.0-alpha/src/` – pinned OpenCV checkout;
- `5.0.0-alpha/build/` – macOS CMake/Ninja build tree;
- `5.0.0-alpha/build-windows-ninja/` – Windows CMake/Ninja build tree;
- `5.0.0-alpha/build-windows-nmake/` – Windows CMake/NMake build tree;
- `5.0.0-alpha/install/` – installation consumed by both C++ and Rust.

Do not commit generated OpenCV sources or binaries.
