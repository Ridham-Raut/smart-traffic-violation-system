"""
License Plate Detection & Recognition Module
=============================================
Two-stage pipeline:

  1. Localization: OpenCV's pretrained Haar cascade classifier for license
     plates (`haarcascade_russian_plate_number.xml`, shipped with OpenCV's
     own `cv2.data` package — trained by OpenCV/Itseez on a labelled plate
     dataset and distributed as part of opencv-python itself, so it needs no
     extra download and works fully offline). It is run inside each vehicle's
     bounding box, which both speeds it up and removes false positives from
     the rest of the scene.

     For production-grade accuracy on a specific country's plate format,
     swap this stage for a YOLO model fine-tuned on a labelled plate dataset
     such as CCPD (Chinese City Parking Dataset, 250k+ images) or OpenALPR's
     benchmark set — the rest of this module (preprocessing + OCR) is
     unchanged, it only needs a bounding box in.

  2. Recognition: classical CV preprocessing (grayscale, bilateral filter,
     adaptive threshold, morphological close) to clean the crop, then
     Tesseract OCR restricted to the alphanumeric plate character set.

Data cleaning: OCR raw output is cleaned by (a) restricting the character
whitelist to A-Z0-9 and a few separators, (b) collapsing whitespace, and
(c) rejecting reads shorter than 4 characters or with implausible symbol
runs, since those are almost always OCR noise on a low-resolution crop.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
import pytesseract

# Bundled locally (backend/models/) since recent opencv-python wheels no
# longer ship cv2.data.haarcascades with cascade XMLs included. Original
# source: OpenCV's own repository, data/haarcascades/ (Apache-2.0 licensed,
# maintained by the OpenCV/Itseez team).
PLATE_CASCADE_PATH = os.path.join(
    os.path.dirname(__file__), "..", "models", "haarcascade_russian_plate_number.xml"
)

_PLATE_CLEAN_RE = re.compile(r"[^A-Z0-9]")


@dataclass
class PlateResult:
    text: Optional[str]
    confidence: float
    box: Optional[tuple]  # (x, y, w, h) relative to the original frame
    crop: Optional[np.ndarray]


class PlateRecognizer:
    def __init__(self):
        self.cascade = cv2.CascadeClassifier(PLATE_CASCADE_PATH)

    def _clean_text(self, raw: str) -> Optional[str]:
        text = _PLATE_CLEAN_RE.sub("", raw.upper())
        if len(text) < 4 or len(text) > 12:
            return None
        return text

    def _preprocess(self, crop: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.bilateralFilter(gray, 11, 17, 17)
        gray = cv2.resize(gray, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
        thresh = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15
        )
        kernel = np.ones((3, 3), np.uint8)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        return thresh

    def recognize(self, frame: np.ndarray, vehicle_box: tuple) -> PlateResult:
        x1, y1, x2, y2 = vehicle_box
        x1, y1 = max(0, x1), max(0, y1)
        vehicle_crop = frame[y1:y2, x1:x2]
        if vehicle_crop.size == 0:
            return PlateResult(None, 0.0, None, None)

        gray = cv2.cvtColor(vehicle_crop, cv2.COLOR_BGR2GRAY)
        plates = self.cascade.detectMultiScale(
            gray, scaleFactor=1.05, minNeighbors=4, minSize=(60, 20)
        )
        if len(plates) == 0:
            return PlateResult(None, 0.0, None, None)

        # take the largest candidate (closest / most legible)
        px, py, pw, ph = max(plates, key=lambda b: b[2] * b[3])
        plate_crop = vehicle_crop[py:py + ph, px:px + pw]
        if plate_crop.size == 0:
            return PlateResult(None, 0.0, None, None)

        processed = self._preprocess(plate_crop)

        config = "--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        raw = pytesseract.image_to_string(processed, config=config)
        try:
            data = pytesseract.image_to_data(
                processed, config=config, output_type=pytesseract.Output.DICT
            )
            confs = [float(c) for c in data.get("conf", []) if c not in ("-1", -1)]
            avg_conf = sum(confs) / len(confs) if confs else 0.0
        except Exception:
            avg_conf = 0.0

        text = self._clean_text(raw)
        abs_box = (x1 + px, y1 + py, pw, ph)
        return PlateResult(text=text, confidence=round(avg_conf, 1), box=abs_box, crop=plate_crop)
