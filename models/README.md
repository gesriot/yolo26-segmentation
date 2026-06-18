# Models

Model binaries are intentionally ignored by Git. Place the YOLO26 segmentation
exports under:

```text
models/yolo26/yolo26{n,s,m,l,x}-seg.onnx
```

Every model must have a documented source/export command, checksum, license,
class list and matching profile under `shared/config/`.

## YOLO26 segmentation models

- Source: Ultralytics YOLO26 segmentation checkpoints (`yolo26{n,s,m,l,x}-seg`).
- Export: ONNX, `imgsz=640`. Exact exporter version and command: not recorded yet.
- Local path: `models/yolo26/yolo26<size>-seg.onnx`.
- Classes: COCO 80 (`shared/classes/coco80.txt`).

OpenCV 5.0.0-alpha loads and executes these exports on macOS arm64. The unconnected
output layer names are `output0` and `output1`.

Observed static output shapes (640×640 input), identical for every size:

- `output0`: `[1, 300, 38]` – end-to-end / NMS-free detections, each row
  `[x1, y1, x2, y2, confidence, class_id, mask_coeff_0 … mask_coeff_31]`;
- `output1`: `[1, 32, 160, 160]` – mask prototypes.
