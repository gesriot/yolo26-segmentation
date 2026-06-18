#!/usr/bin/env bash
set -euo pipefail

readonly ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
readonly OPENCV_VERSION="${OPENCV_VERSION:-5.0.0-alpha}"

case "${OPENCV_VERSION}" in
    5.0.0-alpha)
        # Pinned to the snapshot the opencv Rust crate supports, so one OpenCV
        # build serves both the C++ and Rust implementations.
        readonly OPENCV_COMMIT="616fd509478bce17749cbc94852a1cc50d1e8f06"
        readonly DEFAULT_OPENCV_ROOT="${ROOT_DIR}/third_party/opencv/5.0.0-alpha"
        ;;
    *)
        printf 'Unsupported OpenCV version: %s\n' "${OPENCV_VERSION}" >&2
        exit 1
        ;;
esac

readonly OPENCV_ROOT="${OPENCV_ROOT:-${DEFAULT_OPENCV_ROOT}}"
readonly SOURCE_DIR="${OPENCV_ROOT}/src"
readonly BUILD_DIR="${OPENCV_ROOT}/build"
readonly INSTALL_DIR="${OPENCV_ROOT}/install"
readonly BUILD_TYPE="${BUILD_TYPE:-Release}"
readonly ARCH="${CMAKE_OSX_ARCHITECTURES:-$(uname -m)}"

find_tool() {
    local name="$1"
    local formula="$2"

    if command -v "${name}" >/dev/null 2>&1; then
        command -v "${name}"
        return
    fi

    if command -v brew >/dev/null 2>&1; then
        local candidate
        candidate="$(brew --prefix "${formula}")/bin/${name}"
        if [[ -x "${candidate}" ]]; then
            printf '%s\n' "${candidate}"
            return
        fi
    fi

    printf 'Required tool not found: %s\n' "${name}" >&2
    exit 1
}

readonly CMAKE_BIN="${CMAKE_BIN:-$(find_tool cmake cmake)}"
readonly NINJA_BIN="${NINJA_BIN:-$(find_tool ninja ninja)}"

if [[ ! -d "${SOURCE_DIR}/.git" ]]; then
    mkdir -p "${OPENCV_ROOT}"
    git clone --branch "${OPENCV_VERSION}" --depth 1 \
        https://github.com/opencv/opencv.git "${SOURCE_DIR}"
fi

actual_commit="$(git -C "${SOURCE_DIR}" rev-parse HEAD)"
if [[ "${actual_commit}" != "${OPENCV_COMMIT}" ]]; then
    printf 'Unexpected OpenCV commit: %s (expected %s)\n' \
        "${actual_commit}" "${OPENCV_COMMIT}" >&2
    exit 1
fi

"${CMAKE_BIN}" -S "${SOURCE_DIR}" -B "${BUILD_DIR}" -G Ninja \
    -DCMAKE_MAKE_PROGRAM="${NINJA_BIN}" \
    -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
    -DCMAKE_INSTALL_PREFIX="${INSTALL_DIR}" \
    -DCMAKE_OSX_ARCHITECTURES="${ARCH}" \
    -DBUILD_SHARED_LIBS=ON \
    -DBUILD_LIST=core,imgproc,imgcodecs,dnn,highgui,videoio \
    -DBUILD_TESTS=OFF \
    -DBUILD_PERF_TESTS=OFF \
    -DBUILD_EXAMPLES=OFF \
    -DBUILD_opencv_apps=OFF \
    -DBUILD_opencv_java=OFF \
    -DBUILD_opencv_js=OFF \
    -DBUILD_opencv_python2=OFF \
    -DBUILD_opencv_python3=OFF \
    -DBUILD_JAVA=OFF \
    -DBUILD_PROTOBUF=ON \
    -DOPENCV_FORCE_3RDPARTY_BUILD=ON \
    -DWITH_AVFOUNDATION=ON \
    -DWITH_FFMPEG=OFF \
    -DWITH_GSTREAMER=OFF \
    -DWITH_IPP=OFF \
    -DWITH_ITT=OFF \
    -DWITH_OPENCL=OFF \
    -DOPENCV_DNN_OPENCL=OFF \
    -DWITH_OPENEXR=OFF \
    -DWITH_OPENJPEG=OFF \
    -DWITH_TIFF=OFF \
    -DWITH_WEBP=OFF \
    -DOPENCV_GENERATE_PKGCONFIG=ON

"${CMAKE_BIN}" --build "${BUILD_DIR}" --parallel
"${CMAKE_BIN}" --install "${BUILD_DIR}"

printf 'OpenCV %s installed in %s\n' "${OPENCV_VERSION}" "${INSTALL_DIR}"
readonly OPENCV_CMAKE_PACKAGE="opencv${OPENCV_VERSION%%.*}"
printf 'Use OpenCV_DIR=%s/lib/cmake/%s\n' "${INSTALL_DIR}" "${OPENCV_CMAKE_PACKAGE}"
