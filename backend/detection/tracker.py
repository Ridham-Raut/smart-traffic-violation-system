"""
Lightweight centroid tracker.

Assigns a persistent ID to each detected vehicle across frames by nearest-
centroid matching. This is intentionally simple (no Kalman filter / Hungarian
assignment) so it has zero extra dependencies and runs in real time on CPU;
it is adequate for single-camera, moderate-density traffic scenes typical of
a fixed CCTV pole. For dense multi-lane highway footage, swap in ByteTrack /
DeepSORT (already available as `model.track()` in ultralytics) — the rest of
the pipeline (speed_estimator, plate_recognizer) is agnostic to which tracker
supplies the (track_id, centroid, timestamp) stream.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import math


@dataclass
class Track:
    track_id: int
    cls_name: str
    history: List[Tuple[float, float, float]] = field(default_factory=list)  # (t, x, y)
    box: Tuple[int, int, int, int] = (0, 0, 0, 0)
    last_seen_frame: int = 0
    max_conf: float = 0.0


class CentroidTracker:
    def __init__(self, max_distance: float = 80.0, max_missed: int = 15):
        self.next_id = 1
        self.tracks: Dict[int, Track] = {}
        self.max_distance = max_distance
        self.max_missed = max_missed

    def update(self, detections, frame_idx: int, t: float) -> Dict[int, Track]:
        unmatched_track_ids = set(self.tracks.keys())
        for det in detections:
            cx, cy = det.centroid
            best_id, best_dist = None, self.max_distance
            for tid in unmatched_track_ids:
                trk = self.tracks[tid]
                lx, ly = trk.history[-1][1], trk.history[-1][2]
                dist = math.hypot(cx - lx, cy - ly)
                if dist < best_dist:
                    best_dist, best_id = dist, tid

            if best_id is not None:
                trk = self.tracks[best_id]
                trk.history.append((t, cx, cy))
                trk.box = det.box
                trk.last_seen_frame = frame_idx
                trk.max_conf = max(trk.max_conf, det.conf)
                unmatched_track_ids.discard(best_id)
            else:
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = Track(
                    track_id=tid,
                    cls_name=det.cls_name,
                    history=[(t, cx, cy)],
                    box=det.box,
                    last_seen_frame=frame_idx,
                    max_conf=det.conf,
                )

        # drop stale tracks
        stale = [
            tid for tid, trk in self.tracks.items()
            if frame_idx - trk.last_seen_frame > self.max_missed
        ]
        for tid in stale:
            del self.tracks[tid]

        return self.tracks
