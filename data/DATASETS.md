# Datasets used by this system

This project uses a mix of (a) a bundled, ready-to-run demo clip so the
system works out of the box, and (b) pointers to the standard public
datasets you should plug in for a real deployment. Nothing here is
scraped or unlicensed — every source below is a publicly published
research/demo dataset with its own license, linked at the source.

## 1. Bundled demo video — `data/demo/sample_traffic.mp4`

- Source: Intel IoT DevKit "sample-videos" repository (`car-detection.mp4`),
  https://github.com/intel-iot-devkit/sample-videos — a public repo of
  short clips Intel publishes specifically for demoing computer-vision
  traffic/retail models. Used as-is (no modification needed): it is
  already a clean, correctly-encoded MP4 (768x432, 12.5 fps, 377 frames),
  so no data cleaning step was required beyond verifying it opens
  correctly with OpenCV (done in this project's test run).
- Purpose: lets you run the full pipeline (`python backend/pipeline_demo.py`)
  immediately, with no setup, to see detection + speed + plate stages
  working end to end.

## 2. Vehicle detector weights — YOLOv8n (`yolov8n.pt`)

- Trained on **COCO 2017** (https://cocodataset.org), 330K images / 80
  classes, produced and quality-controlled by the COCO Consortium. Vehicle
  classes used here: car, motorcycle, bus, truck (COCO ids 2/3/5/7).
- We use Ultralytics' official pretrained release rather than retraining —
  this is the standard, recommended starting point for common-object
  detection and is already validated on COCO's held-out val set (the
  cleaning/QA already done by the dataset's maintainers).
- Weights download automatically on first run via the `ultralytics`
  package (from Ultralytics' GitHub release assets).

## 3. Recommended datasets for a production deployment

The demo clip and pretrained YOLO weights are enough to demonstrate the
system. For a real installation you would fine-tune / validate against
data matching your own cameras and region's plate format:

| Purpose | Dataset | Notes |
|---|---|---|
| Vehicle detection, tuned to local traffic mix | **UA-DETRAC** (https://detrac-db.rit.albany.edu) | 140K frames, 8,250 vehicles, annotated boxes + occlusion/weather tags — good for fine-tuning YOLO to CCTV-angle traffic. |
| License plate detection + OCR | **CCPD — Chinese City Parking Dataset** (https://github.com/detectRecog/CCPD) | 250K+ images with pixel-accurate plate boxes across lighting/angle/weather; widely used to train plate detectors. |
| License plate OCR (Latin-alphabet / EU & US style plates) | **OpenALPR benchmark set** (https://github.com/openalpr/benchmarks) | Labelled plate crops across several countries' plate formats — swap in if deploying outside China. |
| Speed-camera calibration reference | Your own site survey (lane width / pole spacing) | Speed accuracy depends on correct pixel→meter calibration for the specific camera, not on a downloadable dataset — see `backend/detection/speed_estimator.py`. |

### Data cleaning applied / required

- **Demo video**: verified it decodes correctly (frame count, fps, resolution
  all sane) — no corrupt frames, no re-encoding needed.
- **COCO / YOLO weights**: no cleaning needed — using an already-validated
  official release rather than raw COCO annotations.
- **If you fine-tune on UA-DETRAC or CCPD**: both datasets ship with some
  mislabelled/occluded boxes; the standard cleaning steps (dropping boxes
  with `<0.5` IoU to a re-verification pass, removing zero-area boxes, and
  de-duplicating near-identical frames from the video-sourced annotations)
  are documented in each dataset's own repo and should be applied before
  fine-tuning — this repo does not re-ship those large datasets, only the
  small demo clip needed to run the pipeline.
