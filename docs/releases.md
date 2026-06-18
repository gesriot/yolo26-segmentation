# Binary releases

The workflow in `.github/workflows/release.yml` builds OpenCV 5 from the pinned
source commit, tests both implementations and publishes four ZIP archives. Each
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
- `classes/coco80.txt`;
- `sample/bus.jpg`;
- project and OpenCV licenses;
- `MODEL_REQUIRED.md` and a short usage guide.

Windows packages additionally include the x64 MSVC runtime DLLs. macOS
executables use `@executable_path` for bundled OpenCV libraries and are ad-hoc
signed after their release rpath is installed.

No `.onnx` file is copied into the staging directory; both packaging scripts
explicitly reject one before creating an archive.

## Windows runner

`scripts/build_ci_windows.ps1` is intentionally separate from local setup. It
uses the complete LLVM/Clang toolchain already present on `windows-latest`,
checks that Clang is new enough for the Rust OpenCV binding generator, and then
calls the reproducible Windows build. It neither installs a second LLVM copy nor
contains workstation-specific drive handling.
