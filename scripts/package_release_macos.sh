#!/usr/bin/env bash
set -euo pipefail

readonly ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
readonly VERSION="${1:-}"
readonly OUTPUT_DIR="${2:-${ROOT_DIR}/dist}"
readonly OPENCV_ROOT="${ROOT_DIR}/third_party/opencv/5.0.0-alpha"
readonly OPENCV_LIB_DIR="${OPENCV_ROOT}/install/lib"
readonly STAGING_ROOT="${OUTPUT_DIR}/.staging-macos"

if [[ ! "${VERSION}" =~ ^v[0-9]+\.[0-9]+\.[0-9]+([.-][0-9A-Za-z.-]+)?$ ]]; then
    printf 'Usage: %s <vMAJOR.MINOR.PATCH> [output-directory]\n' "${BASH_SOURCE[0]}" >&2
    exit 2
fi

for tool in install_name_tool otool codesign ditto; do
    if ! command -v "${tool}" >/dev/null 2>&1; then
        printf 'Required macOS tool not found: %s\n' "${tool}" >&2
        exit 1
    fi
done

readonly CPP_EXECUTABLE="${ROOT_DIR}/build/macos-release/cpp/yolo26-seg"
readonly RUST_EXECUTABLE="${ROOT_DIR}/rust/target/release/yolo26-seg"
for path in "${CPP_EXECUTABLE}" "${RUST_EXECUTABLE}"; do
    if [[ ! -x "${path}" ]]; then
        printf 'Release executable not found: %s\n' "${path}" >&2
        exit 1
    fi
done

mkdir -p "${OUTPUT_DIR}"
rm -rf "${STAGING_ROOT}"
mkdir -p "${STAGING_ROOT}"

package_implementation() {
    local implementation="$1"
    local executable="$2"
    local asset_name="yolo26-seg-${VERSION}-${implementation}-macos-15"
    local package_dir="${STAGING_ROOT}/${asset_name}"
    local archive="${OUTPUT_DIR}/${asset_name}.zip"

    mkdir -p \
        "${package_dir}/classes" \
        "${package_dir}/sample" \
        "${package_dir}/licenses"
    cp "${executable}" "${package_dir}/yolo26-seg"
    cp "${ROOT_DIR}/shared/classes/coco80.txt" "${package_dir}/classes/"
    cp "${ROOT_DIR}/shared/testdata/bus.jpg" "${package_dir}/sample/"
    cp "${ROOT_DIR}/LICENSE" "${package_dir}/LICENSE"
    cp "${ROOT_DIR}/models/README.md" "${package_dir}/MODEL_REQUIRED.md"
    cp "${OPENCV_ROOT}/src/LICENSE" "${package_dir}/licenses/OpenCV-LICENSE"
    cp -R "${OPENCV_ROOT}/install/share/licenses/opencv5" \
        "${package_dir}/licenses/OpenCV-third-party"

    local module
    for module in core dnn highgui videoio imgcodecs imgproc; do
        local library="${OPENCV_LIB_DIR}/libopencv_${module}.500.dylib"
        if [[ ! -e "${library}" ]]; then
            printf 'OpenCV runtime library not found: %s\n' "${library}" >&2
            exit 1
        fi
        cp -L "${library}" "${package_dir}/libopencv_${module}.500.dylib"
    done

    cat >"${package_dir}/README.txt" <<EOF
YOLO26 segmentation ${VERSION} (${implementation}, macos-15)

This archive is self-contained except for the ONNX model. OpenCV 5 runtime
libraries, the COCO class list and a sample image are included.

Example:
  ./yolo26-seg \\
    --model /path/to/yolo26s-seg.onnx \\
    --input sample/bus.jpg \\
    --classes classes/coco80.txt \\
    --output result.png \\
    --json result.json

See MODEL_REQUIRED.md for the expected model names and tensor contract.
EOF

    # CMake embeds its build-tree OpenCV directory as an rpath. Remove every
    # absolute rpath and make the executable resolve the bundled dylibs instead.
    local rpath
    while IFS= read -r rpath; do
        if [[ "${rpath}" == /* ]]; then
            install_name_tool -delete_rpath "${rpath}" "${package_dir}/yolo26-seg"
        fi
    done < <(otool -l "${package_dir}/yolo26-seg" | awk '/LC_RPATH/{getline; getline; print $2}')

    if ! otool -l "${package_dir}/yolo26-seg" |
        awk '/LC_RPATH/{getline; getline; print $2}' |
        grep -Fxq '@executable_path'; then
        install_name_tool -add_rpath '@executable_path' "${package_dir}/yolo26-seg"
    fi

    # Reject accidental Homebrew/build-machine dependencies and verify that
    # every @rpath dependency is present beside the executable.
    local binary dependency
    for binary in "${package_dir}/yolo26-seg" "${package_dir}"/*.dylib; do
        while IFS= read -r dependency; do
            case "${dependency}" in
                @rpath/*)
                    if [[ ! -f "${package_dir}/${dependency##*/}" ]]; then
                        printf 'Bundled dependency is missing: %s (required by %s)\n' \
                            "${dependency}" "${binary}" >&2
                        exit 1
                    fi
                    ;;
                /usr/lib/*|/System/Library/*)
                    ;;
                *)
                    printf 'Non-system absolute dependency found: %s (required by %s)\n' \
                        "${dependency}" "${binary}" >&2
                    exit 1
                    ;;
            esac
        done < <(otool -L "${binary}" | tail -n +2 | awk '{print $1}')
    done

    # install_name_tool invalidates the original ad-hoc signature.
    codesign --force --sign - "${package_dir}"/*.dylib
    codesign --force --sign - "${package_dir}/yolo26-seg"

    if find "${package_dir}" -type f -iname '*.onnx' -print -quit | grep -q .; then
        printf 'An ONNX model was accidentally added to %s\n' "${package_dir}" >&2
        exit 1
    fi

    env DYLD_LIBRARY_PATH= DYLD_FALLBACK_LIBRARY_PATH= \
        "${package_dir}/yolo26-seg" --help >/dev/null

    rm -f "${archive}"
    ditto -c -k --keepParent --norsrc "${package_dir}" "${archive}"
    printf 'Created %s\n' "${archive}"
}

package_implementation cpp "${CPP_EXECUTABLE}"
package_implementation rust "${RUST_EXECUTABLE}"
rm -rf "${STAGING_ROOT}"
