# Smart Traffic Violation Detection System

A working, end-to-end AI traffic violation detector: **vehicle detection
(YOLOv8) → multi-frame tracking → speed estimation → license-plate OCR →
violation logging**, wrapped in a FastAPI backend and a government-portal
styled web dashboard.

This has been built and tested in this environment against a real sample
traffic clip (`data/demo/sample_traffic.mp4`) end-to-end through the actual
HTTP API — not mocked. See `data/DATASETS.md` for exactly what data/models
are used and where they come from.

## What it does

- **Vehicle detection** — YOLOv8n (pretrained on COCO) finds cars,
  motorcycles, buses and trucks in each frame.
- **Tracking** — a lightweight centroid tracker keeps a stable ID on each
  vehicle across frames.
- **Speed estimation** — converts each vehicle's pixel displacement over
  time into km/h using a configurable metres-per-pixel calibration.
- **Violation detection** — flags any vehicle whose estimated speed exceeds
  the posted limit you set.
- **License plate recognition** — localizes the plate on a flagged vehicle
  (Haar-cascade plate detector) and reads it with Tesseract OCR, after
  contrast/threshold cleanup of the crop.
- **Violation log** — every violation is saved with a timestamp, speed,
  plate reading (if legible), vehicle class, and a snapshot image, viewable
  in the dashboard.

## Quick start

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

# Tesseract OCR must be installed as a system binary (not just the pip wrapper):
#   Ubuntu/Debian: sudo apt-get install tesseract-ocr
#   macOS:         brew install tesseract
#   Windows:       https://github.com/UB-Mannheim/tesseract/wiki

cd backend
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

Then open **http://localhost:8000** — click **"Use Sample Traffic Clip"**
to run the full pipeline on the bundled demo video, or upload your own
footage. Set the posted speed limit and the metres-per-pixel calibration
for your camera before running (see "Calibrating speed" below).

The first run downloads nothing extra — YOLO weights (`yolov8n.pt`) are
already bundled in `backend/`.

## Project layout

```
backend/
  app.py                     FastAPI app: REST API + serves the frontend
  detection/
    vehicle_detector.py      YOLOv8 wrapper (vehicle classes only)
    tracker.py                Centroid multi-object tracker
    speed_estimator.py        Pixel-displacement -> km/h
    plate_recognizer.py       Plate localization (Haar cascade) + Tesseract OCR
    pipeline.py                Wires the above together + violation logging
  models/
    haarcascade_russian_plate_number.xml   Plate localization cascade
  data/                       Runtime data: uploads, snapshots, violations.json, outputs
frontend/
  index.html                  Government-style dashboard (vanilla HTML/CSS/JS)
data/
  demo/sample_traffic.mp4     Bundled sample clip (see DATASETS.md)
  DATASETS.md                 Dataset sources, licenses, and cleaning notes
```

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/process` | Start a job — `file` upload or `use_demo=true`, plus `speed_limit_kmh`, `meters_per_pixel` |
| `GET` | `/api/jobs/{job_id}` | Poll job status (`queued` / `processing` / `completed` / `failed`) |
| `GET` | `/api/violations` | List all logged violations |
| `GET` | `/api/violations/{id}` | Single violation record |
| `GET` | `/api/stats` | Aggregate counts (total, by vehicle class, avg/max speed) |

## Calibrating speed for a real camera

`meters_per_pixel` is how many real-world metres one pixel covers along the
direction of travel. For a quick calibration: measure a known distance in
the camera's field of view (e.g. the gap between two lane-marking dashes,
or a road sign spacing), measure that same distance in pixels in a still
frame, and divide metres by pixels. For production accuracy, replace the
single scalar in `speed_estimator.py` with a full homography
(`cv2.findHomography`) from four known ground points to a bird's-eye view —
the module is structured so that only `Calibration`/`estimate_kmh` need to
change; nothing else in the pipeline depends on how calibration is done.

## Honest limitations (read before treating this as production-ready)

- **Plate OCR accuracy** is the weakest stage — the bundled Haar cascade is
  tuned for a specific plate style/angle and will miss plates in a lot of
  real footage; on the bundled demo clip it doesn't read a plate at all
  (the clip is filmed top-down and plates aren't visible). Swap in a plate
  detector trained on CCPD/OpenALPR (see `data/DATASETS.md`) for real
  deployments.
- **Speed accuracy** depends entirely on correct camera calibration — an
  uncalibrated `meters_per_pixel` gives a plausible-looking but wrong
  number.
- **Tracking** is a simple nearest-centroid tracker, not Kalman/DeepSORT —
  fine for single-camera, moderate-density traffic; swap to
  `model.track()` (ByteTrack, built into ultralytics) for dense multi-lane
  footage.
- This is a **prototype/demo**, explicitly labeled as such in the UI — it
  is not affiliated with, and should not be presented as, any real
  government authority or legal enforcement system.
