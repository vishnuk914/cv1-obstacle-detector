"""Create models/model.onnx from the COCO-pretrained YOLO11n.

Run once: pip install ultralytics && python scripts/export_baseline.py
"""
import shutil
from pathlib import Path

from ultralytics import YOLO

path = YOLO("yolo11n.pt").export(format="onnx", imgsz=640, opset=17, simplify=True)
shutil.copy(path, Path(__file__).parent.parent / "models" / "model.onnx")
