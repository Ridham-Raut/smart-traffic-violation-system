"""
Vehicle Detection Module
=========================
Wraps a pretrained YOLOv8 model (trained on the COCO dataset, which includes
car / motorcycle / bus / truck classes) to detect vehicles in a video frame.

Dataset note: the underlying weights (yolov8n.pt) are trained on the
COCO 2017 dataset (https://cocodataset.org) — 330K images / 80 object
classes, produced and cleaned by the COCO Consortium. We use the officially
released, already-validated pretrained weights rather than retraining, which
is standard practice for a detector of common object classes such as
vehicles. No further cleaning is required for inference; the model's own
confidence + NMS thresholds act as the data-quality filter at run time.
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import List

from ultralytics import YOLO

# COCO class ids that correspond to road vehicles
VEHICLE_CLASS_IDS = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    cls_name: str

    @property
    def centroid(self):
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def box(self):
        return (int(self.x1), int(self.y1), int(self.x2), int(self.y2))


class VehicleDetector:
    def __init__(self, weights: str = "yolov8n.pt", conf: float = 0.35, device: str = "cpu"):
        self.model = YOLO(weights)
        self.conf = conf
        self.device = device

    def detect(self, frame: np.ndarray) -> List[Detection]:
        results = self.model.predict(
            frame, conf=self.conf, verbose=False, device=self.device
        )
        detections: List[Detection] = []
        if not results:
            return detections
        r = results[0]
        for box in r.boxes:
            cls_id = int(box.cls[0].item())
            if cls_id not in VEHICLE_CLASS_IDS:
                continue
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0].item())
            detections.append(
                Detection(x1, y1, x2, y2, conf, VEHICLE_CLASS_IDS[cls_id])
            )
        return detections
