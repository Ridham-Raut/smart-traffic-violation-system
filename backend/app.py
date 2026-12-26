"""
AI Traffic Violation Detection System — Backend API
=====================================================
FastAPI application serving:
  - REST endpoints for uploading footage, running the detection pipeline,
    and retrieving violations / stats
  - The static government-style frontend dashboard

Run with:  uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload
(from the project root, with the virtualenv activated)
"""
from __future__ import annotations

import json
import os
import shutil
import uuid
from typing import Optional

from fastapi import FastAPI, UploadFile, File, Form, BackgroundTasks, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from detection.pipeline import ViolationPipeline, VIOLATIONS_FILE, SNAPSHOT_DIR, OUTPUTS_DIR

BASE_DIR = os.path.dirname(__file__)
UPLOAD_DIR = os.path.join(BASE_DIR, "data", "uploads")
FRONTEND_DIR = os.path.join(BASE_DIR, "..", "frontend")
DEMO_VIDEO = os.path.join(BASE_DIR, "..", "data", "demo", "sample_traffic.mp4")

os.makedirs(UPLOAD_DIR, exist_ok=True)

app = FastAPI(title="AI Traffic Violation Detection System")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# in-memory job status board (fine for a single-process demo deployment)
JOBS: dict = {}


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/violations")
def list_violations():
    if not os.path.exists(VIOLATIONS_FILE):
        return []
    with open(VIOLATIONS_FILE) as f:
        return json.load(f)


@app.get("/api/violations/{violation_id}")
def get_violation(violation_id: str):
    if not os.path.exists(VIOLATIONS_FILE):
        raise HTTPException(404, "Not found")
    with open(VIOLATIONS_FILE) as f:
        data = json.load(f)
    for v in data:
        if v["id"] == violation_id:
            return v
    raise HTTPException(404, "Not found")


@app.get("/api/stats")
def stats():
    if not os.path.exists(VIOLATIONS_FILE):
        return {"total_violations": 0, "by_class": {}, "avg_speed": 0}
    with open(VIOLATIONS_FILE) as f:
        data = json.load(f)
    by_class = {}
    speeds = []
    for v in data:
        by_class[v["vehicle_class"]] = by_class.get(v["vehicle_class"], 0) + 1
        if v.get("speed_kmh"):
            speeds.append(v["speed_kmh"])
    return {
        "total_violations": len(data),
        "by_class": by_class,
        "avg_speed": round(sum(speeds) / len(speeds), 1) if speeds else 0,
        "max_speed": max(speeds) if speeds else 0,
    }


def _run_job(job_id: str, video_path: str, speed_limit: float, meters_per_pixel: float, max_frames: Optional[int]):
    JOBS[job_id]["status"] = "processing"
    try:
        pipeline = ViolationPipeline(
            speed_limit_kmh=speed_limit,
            meters_per_pixel=meters_per_pixel,
            job_id=job_id,
        )
        result = pipeline.process_video(video_path, save_annotated=True, max_frames=max_frames)
        JOBS[job_id]["status"] = "completed"
        JOBS[job_id]["result"] = result
    except Exception as e:
        JOBS[job_id]["status"] = "failed"
        JOBS[job_id]["error"] = str(e)


@app.post("/api/process")
async def process_video(
    background_tasks: BackgroundTasks,
    file: Optional[UploadFile] = File(None),
    use_demo: bool = Form(False),
    speed_limit_kmh: float = Form(60.0),
    meters_per_pixel: float = Form(0.05),
    max_frames: Optional[int] = Form(None),
):
    job_id = uuid.uuid4().hex[:10]

    if use_demo or file is None:
        if not os.path.exists(DEMO_VIDEO):
            raise HTTPException(400, "Demo video not available and no file was uploaded")
        video_path = DEMO_VIDEO
    else:
        ext = os.path.splitext(file.filename)[1] or ".mp4"
        video_path = os.path.join(UPLOAD_DIR, f"{job_id}{ext}")
        with open(video_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

    JOBS[job_id] = {"status": "queued", "video": os.path.basename(video_path)}
    background_tasks.add_task(_run_job, job_id, video_path, speed_limit_kmh, meters_per_pixel, max_frames)
    return {"job_id": job_id, "status": "queued"}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(404, "Unknown job")
    return JOBS[job_id]


# static file mounts for generated media
app.mount("/snapshots", StaticFiles(directory=SNAPSHOT_DIR), name="snapshots")
app.mount("/outputs", StaticFiles(directory=OUTPUTS_DIR), name="outputs")

# frontend (mounted last so /api/* routes above take priority)
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
