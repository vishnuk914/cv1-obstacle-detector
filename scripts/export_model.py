"""Turn a trained model into the ONNX file that the app serves.

    python scripts/export_model.py runs/b_640/weights/best.pt

Then check models/model.json: name, version, and "class_ids": [0].
"""
import shutil
import sys
from pathlib import Path

from ultralytics import YOLO

path = YOLO(sys.argv[1]).export(format="onnx", imgsz=640, opset=17, simplify=True)
shutil.copy(path, Path(__file__).parent.parent / "models" / "model.onnx")
