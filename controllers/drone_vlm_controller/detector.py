"""
Classic (non-generative) person detector used by the `yolo` baseline mode.

Prefers Ultralytics YOLOv8n if it is installed; otherwise falls back to torchvision's
COCO-pretrained Faster R-CNN MobileNetV3 (ships with torchvision, weights download once).
Either way: COCO "person" class, GPU only, returns boxes in input-image pixels.
"""

import os

import numpy as np
import torch


class PersonDetector:

    def __init__(self, min_conf: float = 0.25, weights: str = None):
        self.min_conf = min_conf
        self.name = None
        weights = weights or os.environ.get("DRONE_DET_WEIGHTS") or "yolov8n.pt"
        try:
            from ultralytics import YOLO          # optional dependency
            self.model = YOLO(weights)
            self.model.to("cuda:0")
            self.kind = "yolo"
            self.name = "YOLOv8n (COCO)" if os.path.basename(weights) == "yolov8n.pt" else \
                f"YOLOv8n fine-tuned ({os.path.relpath(weights) if os.path.isabs(weights) else weights})"
        except Exception:
            from torchvision.models.detection import (fasterrcnn_mobilenet_v3_large_fpn,
                                                      FasterRCNN_MobileNet_V3_Large_FPN_Weights)
            w = FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
            self.model = fasterrcnn_mobilenet_v3_large_fpn(weights=w, box_score_thresh=min_conf)
            self.model.to("cuda:0").eval()
            self.kind = "torchvision"
            self.name = "Faster R-CNN MobileNetV3-FPN (COCO)"

    @torch.inference_mode()
    def detect(self, rgb: np.ndarray):
        """rgb: HxWx3 uint8. Returns [(x1, y1, x2, y2, conf), ...] for people."""
        if self.kind == "yolo":
            # Ultralytics treats numpy input as BGR (OpenCV order); passing RGB swapped the colours
            # for every Phase 2 YOLO result - fixed in the improvement round, baseline re-run.
            bgr = np.ascontiguousarray(rgb[..., ::-1])
            r = self.model.predict(bgr, imgsz=640, conf=self.min_conf, classes=[0], verbose=False)[0]
            return [tuple(map(float, b)) + (float(c),)
                    for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
        t = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).to("cuda:0")
        out = self.model([t])[0]
        keep = (out["labels"] == 1) & (out["scores"] >= self.min_conf)     # COCO label 1 = person
        return [tuple(map(float, b)) + (float(s),)
                for b, s in zip(out["boxes"][keep].tolist(), out["scores"][keep].tolist())]
