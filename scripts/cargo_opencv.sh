#!/usr/bin/env bash
# Run a command (typically cargo) with the environment needed to build and run
# the Rust crates against the project-local OpenCV 5.0.0-alpha install.
#
#   scripts/cargo_opencv.sh cargo build
#   scripts/cargo_opencv.sh cargo run -p yolo-seg-cli -- --help
set -euo pipefail

readonly ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
readonly OPENCV_INSTALL="${ROOT_DIR}/third_party/opencv/5.0.0-alpha/install"

if [[ ! -d "${OPENCV_INSTALL}" ]]; then
    printf 'OpenCV not found at %s\nRun scripts/build_opencv_macos.sh first.\n' \
        "${OPENCV_INSTALL}" >&2
    exit 1
fi

# Locate libclang from the active Apple toolchain for the opencv binding generator.
libclang_dir=""
for candidate in \
    "$(xcode-select -p 2>/dev/null)/usr/lib" \
    "$(xcode-select -p 2>/dev/null)/Toolchains/XcodeDefault.xctoolchain/usr/lib" \
    /Library/Developer/CommandLineTools/usr/lib; do
    if [[ -f "${candidate}/libclang.dylib" ]]; then
        libclang_dir="${candidate}"
        break
    fi
done
if [[ -z "${libclang_dir}" ]]; then
    printf 'libclang.dylib not found; install the Xcode Command Line Tools.\n' >&2
    exit 1
fi

# The crate's pkg-config probe looks for "opencv4"/"opencv" by default; our
# package is "opencv5".
export OPENCV_PACKAGE_NAME="opencv5"
export PKG_CONFIG_PATH="${OPENCV_INSTALL}/lib/pkgconfig${PKG_CONFIG_PATH:+:${PKG_CONFIG_PATH}}"
export LIBCLANG_PATH="${libclang_dir}"
# libclang (build time) and the OpenCV dylibs (run time) are both resolved here.
export DYLD_FALLBACK_LIBRARY_PATH="${libclang_dir}:${OPENCV_INSTALL}/lib${DYLD_FALLBACK_LIBRARY_PATH:+:${DYLD_FALLBACK_LIBRARY_PATH}}"

if [[ $# -eq 0 ]]; then
    printf 'Usage: %s <command> [args...]\n' "${BASH_SOURCE[0]}" >&2
    exit 2
fi
exec "$@"
