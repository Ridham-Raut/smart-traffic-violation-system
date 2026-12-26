"""
Speed Estimation Module
========================
Converts a track's pixel-space centroid history into a real-world speed
(km/h) using a calibration: how many real-world meters one pixel represents
along the road, in each axis. This is the standard approach for fixed
single-camera speed cameras (no stereo / lidar needed) once the camera is
calibrated against a known reference distance in the scene (e.g. lane
markings, a measured pole spacing, or a homography from 4 known ground
points).

For production use replace `PIXELS_PER_METER` with a proper homography
(cv2.findHomography) mapping image points to a bird's-eye-view ground plane;
this module exposes `set_calibration()` so the API layer can accept that
without changing the estimation logic below.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import math


@dataclass
class Calibration:
    # meters represented by one pixel, in the direction of travel
    meters_per_pixel: float = 0.05
    # smoothing window (number of trailing samples) used for the estimate
    smoothing_window: int = 5


class SpeedEstimator:
    def __init__(self, calibration: Optional[Calibration] = None):
        self.calibration = calibration or Calibration()

    def set_calibration(self, meters_per_pixel: float):
        self.calibration.meters_per_pixel = meters_per_pixel

    def estimate_kmh(self, history) -> Optional[float]:
        """history: list of (t_seconds, x_px, y_px), time-ordered."""
        if len(history) < 2:
            return None

        window = history[-self.calibration.smoothing_window:]
        t0, x0, y0 = window[0]
        t1, x1, y1 = window[-1]
        dt = t1 - t0
        if dt <= 0:
            return None

        dist_px = math.hypot(x1 - x0, y1 - y0)
        dist_m = dist_px * self.calibration.meters_per_pixel
        mps = dist_m / dt
        kmh = mps * 3.6
        return round(kmh, 1)
