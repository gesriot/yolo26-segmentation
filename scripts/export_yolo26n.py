# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "onnx==1.22.0",
#   "onnxruntime==1.27.0",
#   "onnxslim==0.1.94",
#   "torch==2.12.1",
#   "torchvision==0.27.1",
#   "ultralytics==8.4.71",
# ]
#
# [tool.uv.sources]
# torch = [
#   { index = "pytorch-cpu", marker = "sys_platform == 'linux' or sys_platform == 'win32'" },
# ]
# torchvision = [
#   { index = "pytorch-cpu", marker = "sys_platform == 'linux' or sys_platform == 'win32'" },
# ]
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///

"""Download the official YOLO26n segmentation checkpoint and export ONNX."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import os
from pathlib import Path
import shutil
import tempfile
import urllib.request

import onnx
from ultralytics import YOLO


CHECKPOINT_NAME = "yolo26n-seg.pt"
MODEL_NAME = "yolo26n-seg.onnx"
ULTRALYTICS_VERSION = "8.4.71"
CHECKPOINT_SHA256 = "361fbfabab285c3237700b6bb91d7ecfa602cd945fffda8dbe1242829b71e73f"
LICENSE_URL = (
    "https://raw.githubusercontent.com/ultralytics/ultralytics/"
    f"v{ULTRALYTICS_VERSION}/LICENSE"
)
LICENSE_SHA256 = "0d96a4ff68ad6d4b6f1f30f713b18d5184912ba8dd389f86aa7710db079abcb0"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_license(destination: Path) -> None:
    request = urllib.request.Request(LICENSE_URL, headers={"User-Agent": "yolo26-release"})
    with urllib.request.urlopen(request) as response, destination.open("wb") as output:
        shutil.copyfileobj(response, output)
    actual_hash = sha256(destination)
    if actual_hash != LICENSE_SHA256:
        raise RuntimeError(
            f"Unexpected Ultralytics license hash: {actual_hash} "
            f"(expected {LICENSE_SHA256})"
        )


def normalize_onnx(path: Path) -> None:
    """Remove volatile export metadata so identical inputs produce identical bytes."""
    model = onnx.load(path)
    metadata = [
        (entry.key, entry.value)
        for entry in model.metadata_props
        if entry.key != "date"
    ]
    model.ClearField("metadata_props")
    for key, value in metadata:
        entry = model.metadata_props.add()
        entry.key = key
        entry.value = value
    onnx.save_model(model, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="yolo26n-export-") as temporary_directory:
        work_dir = Path(temporary_directory)
        previous_directory = Path.cwd()
        previous_config = os.environ.get("YOLO_CONFIG_DIR")
        os.environ["YOLO_CONFIG_DIR"] = str(work_dir / "ultralytics-config")
        os.chdir(work_dir)
        try:
            model = YOLO(CHECKPOINT_NAME)
            checkpoint = work_dir / CHECKPOINT_NAME
            exported = Path(
                model.export(
                    format="onnx",
                    dynamic=False,
                    simplify=True,
                    imgsz=640,
                )
            )
            if not exported.is_absolute():
                exported = work_dir / exported
            if not checkpoint.is_file() or not exported.is_file():
                raise RuntimeError("Ultralytics did not produce the expected checkpoint/ONNX files")

            normalize_onnx(exported)
            checkpoint_hash = sha256(checkpoint)
            if checkpoint_hash != CHECKPOINT_SHA256:
                raise RuntimeError(
                    f"Unexpected {CHECKPOINT_NAME} hash: {checkpoint_hash} "
                    f"(expected {CHECKPOINT_SHA256})"
                )
            destination_model = output_dir / MODEL_NAME
            shutil.copy2(exported, destination_model)
            model_hash = sha256(destination_model)
        finally:
            os.chdir(previous_directory)
            if previous_config is None:
                os.environ.pop("YOLO_CONFIG_DIR", None)
            else:
                os.environ["YOLO_CONFIG_DIR"] = previous_config

    license_path = output_dir / "ULTRALYTICS-AGPL-3.0.txt"
    download_license(license_path)

    versions = {
        package: importlib.metadata.version(package)
        for package in ("ultralytics", "onnx", "onnxslim", "onnxruntime", "torch")
    }
    version_lines = "\n".join(f"- `{name}=={version}`" for name, version in versions.items())
    info = f"""# Bundled YOLO26n segmentation model

- Source checkpoint: `{CHECKPOINT_NAME}`, downloaded by the official Ultralytics library.
- Checkpoint SHA-256: `{checkpoint_hash}`.
- Exported file: `{MODEL_NAME}`.
- ONNX SHA-256: `{model_hash}`.
- Export settings: `format=\"onnx\"`, `dynamic=False`, `simplify=True`, `imgsz=640`.
- Normalization: volatile Ultralytics `date` metadata removed for byte reproducibility.
- Reproduction command: `uv run --script --locked scripts/export_yolo26n.py --output-dir <dir>`.

Exporter environment:

{version_lines}

## License

The Ultralytics software and pretrained model are distributed under the
GNU Affero General Public License v3.0 unless covered by a separate Ultralytics
Enterprise License. The full AGPL-3.0 text supplied by Ultralytics v{ULTRALYTICS_VERSION}
is included as `licenses/Ultralytics-AGPL-3.0.txt` in the release archive.

Upstream license: {LICENSE_URL}
"""
    (output_dir / "MODEL_INFO.md").write_text(info, encoding="utf-8")

    print(f"Checkpoint SHA-256: {checkpoint_hash}")
    print(f"ONNX SHA-256:       {model_hash}")
    print(f"Exported:           {destination_model} ({destination_model.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
