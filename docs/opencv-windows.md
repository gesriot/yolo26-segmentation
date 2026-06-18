# OpenCV source build on Windows

## Pinned baseline

- OpenCV tag: `5.0.0-alpha`
- Peeled tag commit: `616fd509478bce17749cbc94852a1cc50d1e8f06`
- Target: Windows x64 with the MSVC ABI
- Build type: Release by default
- Library type: shared (`.dll` plus MSVC import libraries)
- Install prefix: `third_party/opencv/5.0.0-alpha/install`

The commit and enabled modules match the macOS build. One project-local OpenCV
installation is consumed by both the C++ project and the Rust `opencv` crate.

## Prerequisites

Install:

1. Visual Studio 2022 or newer with **Desktop development with C++** and a
   Windows 10/11 SDK;
2. CMake 3.24 or newer;
3. Git;
4. A full LLVM/Clang toolchain (both `clang.exe` and `libclang.dll`) for the
   Rust bindings — **Clang 19 or newer**;
5. Rust through rustup (the pinned toolchain is in `rust/rust-toolchain.toml`).

Ninja is optional but strongly recommended. Without it, the scripts use the
single-process `NMake Makefiles` generator. The scripts discover LLVM under
`%ProgramFiles%\LLVM`, `H:\Program Files\LLVM` and `C:\Program Files\LLVM`; if it
lives elsewhere, set `LIBCLANG_PATH` to the directory containing `libclang.dll`
(the matching `clang.exe` must sit next to it or be on `PATH`).
If Visual Studio cannot be discovered, set `VCVARS64_PATH` to its
`VC\Auxiliary\Build\vcvars64.bat` file.

Why a full LLVM and not just `libclang.dll`: the `opencv` crate's binding
generator runs `clang.exe` to discover the system include paths, so the DLL
alone (e.g. the `libclang` pip wheel) is not enough. The version floor of 19 is
required because the Visual Studio 17.1x/18 MSVC standard library rejects older
Clang with `STL1000`, and `clang.exe` and `libclang.dll` must be the *same*
version so the Clang resource headers parse. LLVM 19–22 have all been used
successfully. `OPENCV_DISABLE_PROBES` is set so the crate uses its deterministic
environment probe (`OPENCV_LINK_LIBS`/`OPENCV_LINK_PATHS`/`OPENCV_INCLUDE_PATHS`),
because the cmake probe mangles absolute Windows library paths.

## Build and test both implementations

From an ordinary PowerShell terminal in the repository root:

```powershell
.\scripts\build_windows.ps1
```

The script performs, in order:

- a pinned OpenCV checkout, commit verification, build and local install;
- C++ configure/build and `ctest`;
- Rust workspace build and `cargo test` against the same OpenCV DLLs;
- Rust end-to-end inference when any local `yolo26{n,s,m,l,x}-seg.onnx` is present;
- a field-by-field comparison with the matching C++ inference result.

If the repository path contains `!` (which NMake treats as syntax), the scripts
temporarily map the repository to an unused drive letter and remove that mapping
when the build finishes.

Useful options:

```powershell
# Reuse an existing OpenCV install.
.\scripts\build_windows.ps1 -SkipOpenCV

# Build only; do not run tests or inference.
.\scripts\build_windows.ps1 -SkipTests

# Select Debug or provide an explicit Ninja executable.
.\scripts\build_windows.ps1 -Configuration Debug -NinjaPath C:\tools\ninja.exe
```

## Build only OpenCV

```powershell
.\scripts\build_opencv_windows.ps1
```

The configuration enables `core`, `imgproc`, `imgcodecs`, `dnn`, `highgui` and
`videoio`, uses bundled Protobuf, enables Media Foundation, and disables OpenCL,
FFmpeg, GStreamer, IPP, tests, examples, Java and Python bindings. It is safe to
rerun; CMake rebuilds only invalidated files. The pinned OpenCV alpha headers
declare five `core`/`dnn` methods without definitions, and the Rust generator
correctly emits bindings for them. Minimal delegating definitions are added
through the reproducible hooks and compatibility sources under `scripts/`;
the downloaded OpenCV checkout is not modified.

## Run Cargo commands manually

The wrapper locates MSVC and libclang, points the crate at the local OpenCV CMake
package, and prepends the OpenCV DLL directory to `PATH`:

```powershell
Push-Location rust
..\scripts\cargo_opencv.ps1 cargo build --release --locked
..\scripts\cargo_opencv.ps1 cargo test --release --locked
Pop-Location
```

## Use the CMake preset manually

The preset assumes MSVC is already active. Use a Developer PowerShell terminal,
and keep the OpenCV `bin` directory in `PATH` while running tests:

```powershell
cmake --preset windows-release
cmake --build --preset windows-release
$env:Path = "$PWD\third_party\opencv\5.0.0-alpha\install\bin;$env:Path"
ctest --preset windows-release
```

## Generated directories

These directories are ignored by Git and may be removed independently for a
clean rebuild:

- `third_party/opencv/5.0.0-alpha/build-windows-ninja`;
- `third_party/opencv/5.0.0-alpha/build-windows-nmake`;
- `third_party/opencv/5.0.0-alpha/install`;
- `third_party/opencv/5.0.0-alpha/src`;
- `build/windows-release-ninja`, `build/windows-release-nmake` and Debug variants;
- `rust/target`.
