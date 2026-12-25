"""Compare input sizes: time per frame on ONE CPU core, and obstacles found.

    python scripts/measure_sizes.py --model runs/b_640/weights/best.pt

The model is not retrained, only run at each size. Used for the scaling answers.
"""
import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "service"))
sys.path.insert(0, str(ROOT / "scripts"))
from detector import Detector  # noqa: E402
from evaluate import match, read_labels  # noqa: E402

DATA = ROOT / "data" / "modd2"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=[320, 480, 640, 960, 1280])
    args = parser.parse_args()
    names = (DATA / "b_test.txt").read_text().split()

    print("size | ms on one core | found | under 16 px | false alarms")
    for size in args.sizes:
        folder = Path(tempfile.mkdtemp())
        exported = YOLO(args.model).export(format="onnx", imgsz=size, opset=17,
                                           simplify=True, verbose=False)
        shutil.move(exported, folder / "model.onnx")
        info = {"file": "model.onnx", "name": str(size), "class_ids": [0]}
        (folder / "model.json").write_text(json.dumps(info))

        # Speed: one core, on 640 x 480 frames as in scaling question 1.
        one_core = Detector(folder, threads=1)
        frames = [cv2.resize(cv2.imread(str(DATA / n)), (640, 480)) for n in names[::15]]
        one_core.detect(frames[0])  # warm-up
        times = []
        for frame in frames:
            start = time.perf_counter()
            one_core.detect(frame)
            times.append((time.perf_counter() - start) * 1000)

        # Accuracy: full-size test frames at confidence 0.25.
        detector = Detector(folder)
        found, heights, false_alarms = [], [], 0
        for name in names:
            image = cv2.imread(str(DATA / name))
            boxes = np.array([list(b.values()) for b in detector.detect(image)]).reshape(-1, 5)
            truth = read_labels(DATA / "labels" / f"{Path(name).stem}.txt",
                                image.shape[1], image.shape[0])
            correct, hits = match(boxes, truth)
            false_alarms += sum(1 for _, hit in correct if not hit)
            found += list(hits)
            heights += list(truth[:, 3] - truth[:, 1])
        found, small = np.array(found), np.array(heights) < 16
        print(f"{size:4} | {np.median(times):14.1f} | {found.sum()} of {len(found)} | "
              f"{found[small].sum()} of {small.sum()} | {false_alarms}", flush=True)


if __name__ == "__main__":
    main()
