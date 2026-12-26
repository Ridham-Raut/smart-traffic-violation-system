"""
Traffic Violation Detection Pipeline
=====================================
Ties together: vehicle detection (YOLOv8) -> tracking (centroid tracker) ->
speed estimation -> license plate recognition -> violation logging.

Runs on a video file frame-by-frame. Produces:
  - an annotated output video (boxes, speed, plate text overlaid)
  - a list of Violation records (over-speed vehicles), each with a
    timestamp, measured speed, plate text (if read), and saved snapshot
    image, written to backend/data/violations.json and
    backend/data/snapshots/*.jpg
"""
from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass, asdict
from typing import List, Optional

import cv2

from .vehicle_detector import VehicleDetector
from .tracker import CentroidTracker
from .speed_estimator import SpeedEstimator, Calibration
from .plate_recognizer import PlateRecognizer

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
SNAPSHOT_DIR = os.path.join(DATA_DIR, "snapshots")
VIOLATIONS_FILE = os.path.join(DATA_DIR, "violations.json")
OUTPUTS_DIR = os.path.join(DATA_DIR, "outputs")

os.makedirs(SNAPSHOT_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)


@dataclass
class Violation:
    id: str
    track_id: int
    violation_type: str
    speed_kmh: Optional[float]
    speed_limit_kmh: float
    plate_text: Optional[str]
    plate_confidence: float
    vehicle_class: str
    timestamp: str
    video_time_s: float
    snapshot_path: str


class ViolationPipeline:
    def __init__(
        self,
        speed_limit_kmh: float = 60.0,
        meters_per_pixel: float = 0.05,
        conf_threshold: float = 0.35,
        weights: str = "yolov8n.pt",
        job_id: Optional[str] = None,
    ):
        self.detector = VehicleDetector(weights=weights, conf=conf_threshold)
        self.tracker = CentroidTracker()
        self.speed_estimator = SpeedEstimator(Calibration(meters_per_pixel=meters_per_pixel))
        self.plate_recognizer = PlateRecognizer()
        self.speed_limit_kmh = speed_limit_kmh
        self.job_id = job_id or uuid.uuid4().hex[:8]
        self.flagged_track_ids = set()
        self.violations: List[Violation] = []

    def _log_violation(self, frame, trk, speed, vehicle_type="OVER_SPEED"):
        if trk.track_id in self.flagged_track_ids:
            return
        self.flagged_track_ids.add(trk.track_id)

        plate = self.plate_recognizer.recognize(frame, trk.box)

        x1, y1, x2, y2 = trk.box
        pad = 15
        h, w = frame.shape[:2]
        sx1, sy1 = max(0, x1 - pad), max(0, y1 - pad)
        sx2, sy2 = min(w, x2 + pad), min(h, y2 + pad)
        snapshot = frame[sy1:sy2, sx1:sx2].copy()

        cv2.rectangle(snapshot, (0, 0), (snapshot.shape[1] - 1, snapshot.shape[0] - 1), (0, 0, 255), 3)

        vid = uuid.uuid4().hex[:10]
        snap_name = f"{self.job_id}_{vid}.jpg"
        snap_path = os.path.join(SNAPSHOT_DIR, snap_name)
        cv2.imwrite(snap_path, snapshot)

        violation = Violation(
            id=vid,
            track_id=trk.track_id,
            violation_type=vehicle_type,
            speed_kmh=speed,
            speed_limit_kmh=self.speed_limit_kmh,
            plate_text=plate.text,
            plate_confidence=plate.confidence,
            vehicle_class=trk.cls_name,
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"),
            video_time_s=round(trk.history[-1][0], 2),
            snapshot_path=f"/snapshots/{snap_name}",
        )
        self.violations.append(violation)
        self._persist()
        return violation

    def _persist(self):
        existing = []
        if os.path.exists(VIOLATIONS_FILE):
            try:
                with open(VIOLATIONS_FILE) as f:
                    existing = json.load(f)
            except Exception:
                existing = []
        existing = [v for v in existing if v.get("_job_id") != self.job_id]
        for v in self.violations:
            d = asdict(v)
            d["_job_id"] = self.job_id
            existing.append(d)
        with open(VIOLATIONS_FILE, "w") as f:
            json.dump(existing, f, indent=2)

    def process_video(self, video_path: str, save_annotated: bool = True, max_frames: Optional[int] = None):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        writer = None
        out_path = os.path.join(OUTPUTS_DIR, f"{self.job_id}_annotated.mp4")
        if save_annotated:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

        frame_idx = 0
        stats = {"frames_processed": 0, "vehicles_seen": set(), "violations": 0}

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if max_frames and frame_idx >= max_frames:
                break

            t = frame_idx / fps
            detections = self.detector.detect(frame)
            tracks = self.tracker.update(detections, frame_idx, t)

            for tid, trk in tracks.items():
                stats["vehicles_seen"].add(tid)
                speed = self.speed_estimator.estimate_kmh(trk.history)
                x1, y1, x2, y2 = trk.box
                is_violation = speed is not None and speed > self.speed_limit_kmh
                color = (0, 0, 255) if is_violation else (0, 200, 0)

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                label = f"ID{tid} {trk.cls_name}"
                if speed is not None:
                    label += f" {speed:.0f} km/h"
                cv2.putText(frame, label, (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

                if is_violation:
                    self._log_violation(frame, trk, speed)

            if writer is not None:
                writer.write(frame)

            frame_idx += 1
            stats["frames_processed"] = frame_idx

        cap.release()
        if writer is not None:
            writer.release()

        stats["vehicles_seen"] = len(stats["vehicles_seen"])
        stats["violations"] = len(self.violations)
        stats["output_video"] = f"/outputs/{os.path.basename(out_path)}" if save_annotated else None
        stats["violation_records"] = [asdict(v) for v in self.violations]
        stats["job_id"] = self.job_id
        return stats
