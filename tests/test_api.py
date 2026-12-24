"""Run from the project root: pytest"""
import os
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from fastapi.testclient import TestClient

ROOT = Path(__file__).parent.parent
os.environ["MODEL_DIR"] = str(ROOT / "models")
sys.path.insert(0, str(ROOT / "service"))

from app import app, detector  # noqa: E402
from detector import non_max_suppression  # noqa: E402

client = TestClient(app)
IMAGE = np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8)
PNG = cv2.imencode(".png", IMAGE)[1].tobytes()


def make_clip(path, frames, fps=10):
    writer = imageio_ffmpeg.write_frames(str(path), (64, 48), fps=fps, macro_block_size=2)
    writer.send(None)
    for _ in range(frames):
        writer.send(np.zeros((48, 64, 3), np.uint8))
    writer.close()
    return path.read_bytes()


def test_health():
    body = client.get("/health").json()
    assert body["status"] == "ready" and body["model"] and body["version"]


def test_api_gives_same_boxes_as_detector():
    response = client.post("/detect?conf=0.01", files={"file": PNG})
    assert response.status_code == 200
    assert response.json() == detector.detect(IMAGE, 0.01)


def test_bad_inputs_get_clear_messages():
    for data in (b"hello", b""):
        for url in ("/detect", "/detect/video"):
            response = client.post(url, files={"file": ("x", data)})
            assert response.status_code == 400 and response.json()["detail"]


def test_video(tmp_path):
    body = client.post("/detect/video", files={"file": make_clip(tmp_path / "a.mp4", 12)}).json()
    assert len(body["frames"]) == 12
    assert client.get(body["video_url"]).headers["content-type"] == "video/mp4"


def test_long_video_is_refused(tmp_path):
    response = client.post("/detect/video", files={"file": make_clip(tmp_path / "b.mp4", 230)})
    assert response.status_code == 400 and "longer" in response.json()["detail"]


def test_nms_drops_overlapping_box():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], float)
    assert non_max_suppression(boxes, np.array([0.9, 0.8, 0.7]), 0.5) == [0, 2]
