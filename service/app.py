"""Model service: turns uploads into boxes."""
import os
import tempfile
import time
import uuid
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, Response, UploadFile
from fastapi.responses import FileResponse

from detector import Detector, draw

MODEL_DIR = os.getenv("MODEL_DIR", "/models")
MAX_IMAGE_MB, MAX_VIDEO_MB, MAX_SECONDS = 20, 100, 20
CLIP_DIR = Path(tempfile.gettempdir()) / "clips"
CLIP_DIR.mkdir(exist_ok=True)

app = FastAPI(title="Obstacle detector")
detector = Detector(MODEL_DIR)
Confidence = Query(0.25, ge=0.01, le=1.0, description="Lowest score to return")


def read_upload(file, limit_mb):
    data = file.file.read(limit_mb * 1024 * 1024 + 1)
    if not data:
        raise HTTPException(400, "The uploaded file is empty.")
    if len(data) > limit_mb * 1024 * 1024:
        raise HTTPException(413, f"The file is larger than {limit_mb} MB.")
    return data


def read_image(file):
    data = read_upload(file, MAX_IMAGE_MB)
    try:
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        image = None
    if image is None:
        raise HTTPException(400, "This is not an image we can read. Use JPG or PNG.")
    return image


@app.get("/health")
def health():
    return {
        "status": "ready",
        "model": detector.info["name"],
        "version": detector.info["version"],
        "trained_on": detector.info["trained_on"],
    }


@app.post("/detect")
def detect(file: UploadFile = File(...), conf: float = Confidence):
    return detector.detect(read_image(file), conf)


@app.post("/detect/annotated")
def detect_annotated(file: UploadFile = File(...), conf: float = Confidence):
    image = read_image(file)
    _, jpg = cv2.imencode(".jpg", draw(image, detector.detect(image, conf)))
    return Response(jpg.tobytes(), media_type="image/jpeg")


@app.post("/detect/video")
def detect_video(file: UploadFile = File(...), conf: float = Confidence):
    data = read_upload(file, MAX_VIDEO_MB)
    delete_old_clips()
    clip_id = uuid.uuid4().hex
    source, target = CLIP_DIR / f"{clip_id}.upload", CLIP_DIR / f"{clip_id}.mp4"
    source.write_bytes(data)
    video = cv2.VideoCapture(str(source))
    writer = None
    try:
        fps = video.get(cv2.CAP_PROP_FPS)
        if not video.isOpened() or not 1 <= fps <= 240:
            raise HTTPException(400, "This is not a video we can read. Use MP4.")
        frames = []
        while True:
            ok, frame = video.read()
            if not ok:
                break
            # Count real frames, because the length in a file's header can be wrong.
            if len(frames) >= fps * MAX_SECONDS + 1:
                raise HTTPException(400, f"The clip is longer than {MAX_SECONDS} seconds.")
            # H.264 needs even dimensions, so drop a last odd row or column.
            frame = frame[: frame.shape[0] // 2 * 2, : frame.shape[1] // 2 * 2]
            if writer is None:
                size = (frame.shape[1], frame.shape[0])
                writer = imageio_ffmpeg.write_frames(
                    str(target), size, pix_fmt_in="bgr24", fps=fps,
                    codec="libx264", macro_block_size=2,
                )
                writer.send(None)  # start ffmpeg
            boxes = detector.detect(frame, conf)
            writer.send(np.ascontiguousarray(draw(frame, boxes)))
            frames.append({"frame": len(frames), "boxes": boxes})
        if not frames:
            raise HTTPException(400, "The video has no frames we can read.")
    except HTTPException:
        if writer is not None:
            writer.close()
            writer = None
        target.unlink(missing_ok=True)
        raise
    finally:
        if writer is not None:
            writer.close()
        video.release()
        source.unlink(missing_ok=True)
    return {"fps": fps, "video_url": f"/detect/video/{clip_id}", "frames": frames}


@app.get("/detect/video/{clip_id}")
def get_clip(clip_id: uuid.UUID):  # the UUID type blocks made-up file paths
    path = CLIP_DIR / f"{clip_id.hex}.mp4"
    if not path.exists():
        raise HTTPException(404, "Clip not found. Clips are deleted after an hour.")
    return FileResponse(path, media_type="video/mp4", filename="annotated.mp4",
                        content_disposition_type="inline")


def delete_old_clips():
    for path in CLIP_DIR.iterdir():
        if time.time() - path.stat().st_mtime > 3600:
            path.unlink(missing_ok=True)
