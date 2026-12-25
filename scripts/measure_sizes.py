"""Compare input sizes: time per frame on ONE CPU core, and obstacles found.

    python scripts/measure_sizes.py --model runs/b_640/weights/best.pt
    python scripts/measure_sizes.py --model runs/b_640/weights/best.pt --times-only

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


def export(model, size):
    """Export the model at one input size and return its folder."""
    folder = Path(tempfile.mkdtemp())
    exported = YOLO(model).export(format="onnx", imgsz=size, opset=17, simplify=True,
                                  device="cpu", verbose=False)
    shutil.move(exported, folder / "model.onnx")
    info = {"file": "model.onnx", "name": str(size), "class_ids": [0]}
    (folder / "model.json").write_text(json.dumps(info))
    return folder


def time_one_core(folder, frames):
    """Median milliseconds per frame, using one CPU core."""
    detector = Detector(folder, threads=1)
    detector.detect(frames[0])  # warm-up
    times = []
    for frame in frames:
        start = time.perf_counter()
        detector.detect(frame)
        times.append((time.perf_counter() - start) * 1000)
    return np.median(times)


def count_found(folder, names):
    """Compare boxes at confidence 0.25 with the labels on the Split B test set."""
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
    return (f"found {found.sum()} of {len(found)}, under 16 px {found[small].sum()} "
            f"of {small.sum()}, false alarms {false_alarms}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=[320, 480, 640, 960, 1280])
    parser.add_argument("--times-only", action="store_true")
    args = parser.parse_args()

    names = (DATA / "b_test.txt").read_text().split()
    # 640 x 480 frames, as in scaling question 1.
    frames = [cv2.resize(cv2.imread(str(DATA / n)), (640, 480)) for n in names[::15]]
    folders = {size: export(args.model, size) for size in args.sizes}

    # A laptop can slow down for a while to save power, so time every size in
    # turn, four times over, and look at all the rounds.
    rounds = [{s: time_one_core(f, frames) for s, f in folders.items()} for _ in range(4)]
    print("\nMilliseconds per frame on one core")
    for size in args.sizes:
        values = [r[size] for r in rounds]
        print(f"{size:4}: fastest round {min(values):6.1f}   all rounds "
              + "  ".join(f"{v:.1f}" for v in values), flush=True)

    if not args.times_only:
        for size, folder in folders.items():
            print(f"{size:4}: {count_found(folder, names)}", flush=True)


if __name__ == "__main__":
    main()
