# Models

Model binaries are intentionally ignored by Git. Local YOLO26 segmentation
exports live under:

```text
models/yolo26/yolo26{n,s,m,l,x}-seg.onnx
```

Every model must have a documented source/export command, checksum, license,
class list and matching profile under `shared/config/`.

## YOLO26 segmentation models

- Source: official Ultralytics YOLO26 segmentation checkpoints
  (`yolo26{n,s,m,l,x}-seg`).
- Bundled release model: `yolo26n-seg.pt`, checkpoint SHA-256
  `361fbfabab285c3237700b6bb91d7ecfa602cd945fffda8dbe1242829b71e73f`.
- Exporter: Ultralytics `8.4.71`, ONNX `1.22.0`, onnxslim `0.1.94`,
  ONNX Runtime `1.27.0`, PyTorch `2.12.1`.
- Export: ONNX, static input, simplified graph, `imgsz=640`.
- Reproduce: `uv run --script --locked scripts/export_yolo26n.py --output-dir <dir>`.
- Local path: `models/yolo26/yolo26<size>-seg.onnx`.
- Classes: COCO 80 (`shared/classes/coco80.txt`).
- License: Ultralytics AGPL-3.0 unless covered by a separate Enterprise
  License. Release archives include the upstream license text and generated
  provenance/checksum metadata.

OpenCV 5.0.0-alpha loads and executes these exports on macOS arm64. The unconnected
output layer names are `output0` and `output1`.

Observed static output shapes (640×640 input), identical for every size:

- `output0`: `[1, 300, 38]` – end-to-end / NMS-free detections, each row
  `[x1, y1, x2, y2, confidence, class_id, mask_coeff_0 … mask_coeff_31]`;
- `output1`: `[1, 32, 160, 160]` – mask prototypes.
