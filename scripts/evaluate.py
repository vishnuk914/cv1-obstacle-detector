"""Measure mAP50 and CPU speed on a test set.

    python scripts/evaluate.py --model yolo11n.pt --classes 8 --split b
    python scripts/evaluate.py --model runs/b_640/weights/best.pt --split b
    python scripts/evaluate.py --model models --split b      (the served ONNX model)

The ONNX model runs through service/detector.py, the same code as the API.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "service"))
CONF = 0.001  # mAP needs the low-scoring boxes too
IOU_NMS = 0.5


def load_model(path, classes, imgsz):
    """Return a function: image -> array of x1, y1, x2, y2, score."""
    if Path(path).is_dir():
        from detector import Detector

        detector = Detector(path)

        def run(image):
            boxes = detector.detect(image, CONF, IOU_NMS)
            return np.array([list(b.values()) for b in boxes]).reshape(-1, 5)
    else:
        from ultralytics import YOLO

        model = YOLO(path)

        def run(image):
            result = model.predict(image, imgsz=imgsz, conf=CONF, iou=IOU_NMS,
                                   classes=classes, device="cpu", verbose=False)[0]
            return result.boxes.data[:, :5].cpu().numpy()
    return run


def read_labels(path, width, height):
    rows = [list(map(float, line.split()))[1:] for line in path.read_text().splitlines()]
    rows = np.unique(np.array(rows).reshape(-1, 4), axis=0)  # a few boxes are listed twice
    cx, cy, w, h = rows.T
    return np.stack([(cx - w / 2) * width, (cy - h / 2) * height,
                     (cx + w / 2) * width, (cy + h / 2) * height], axis=1)


def iou_with_all(box, others):
    x1, y1 = np.maximum(box[0], others[:, 0]), np.maximum(box[1], others[:, 1])
    x2, y2 = np.minimum(box[2], others[:, 2]), np.minimum(box[3], others[:, 3])
    overlap = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1])
    return overlap / (area + areas - overlap)


def match(predictions, truth):
    """Mark each prediction right or wrong. Each real box can be found only once."""
    found = np.zeros(len(truth), bool)
    correct = []
    for p in predictions[predictions[:, 4].argsort()[::-1]]:
        hit = False
        if len(truth):
            overlaps = np.where(found, 0, iou_with_all(p, truth))
            best = overlaps.argmax()
            hit = overlaps[best] >= 0.5
            found[best] |= hit
        correct.append((p[4], hit))
    return correct, found


def average_precision(matches, total):
    """Area under the precision-recall curve."""
    if not matches or total == 0:
        return 0.0
    hits = np.array([hit for _, hit in sorted(matches, key=lambda m: -m[0])])
    true_positives = hits.cumsum()
    recall = true_positives / total
    precision = true_positives / np.arange(1, len(hits) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum(np.diff(recall, prepend=0) * precision))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", choices=["a", "b"], required=True)
    parser.add_argument("--part", choices=["val", "test"], default="test")
    parser.add_argument("--classes", type=int, nargs="*", default=None)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--data", default=str(ROOT / "data" / "modd2"))
    args = parser.parse_args()

    data = Path(args.data)
    run = load_model(args.model, args.classes, args.imgsz)
    names = (data / f"{args.split}_{args.part}.txt").read_text().split()
    run(cv2.imread(str(data / names[0])))  # warm-up, not timed

    matches, seconds = [], []
    by_sequence = {}  # sequence name -> its matches and number of obstacles
    sizes, found_at_25 = [], []
    for name in names:
        image = cv2.imread(str(data / name))
        start = time.perf_counter()
        predictions = run(image)
        seconds.append(time.perf_counter() - start)
        truth = read_labels(data / "labels" / f"{Path(name).stem}.txt",
                            image.shape[1], image.shape[0])
        correct = match(predictions, truth)[0]
        matches += correct
        group = by_sequence.setdefault(Path(name).stem.rsplit("_", 1)[0], [[], 0])
        group[0] += correct
        group[1] += len(truth)
        found_at_25 += list(match(predictions[predictions[:, 4] >= 0.25], truth)[1])
        sizes += list(truth[:, 3] - truth[:, 1])

    sizes, found_at_25 = np.array(sizes), np.array(found_at_25)
    print(f"Model {args.model}, split {args.split.upper()} {args.part}: "
          f"{len(names)} frames, {len(sizes)} obstacles")
    print(f"mAP50: {average_precision(matches, len(sizes)):.3f}")
    print(f"Median ms per frame (CPU): {np.median(seconds) * 1000:.1f}")
    print("Obstacles found at confidence 0.25, by height in pixels:")
    for low, high in ((0, 8), (8, 16), (16, 32), (32, 10000)):
        group = (sizes >= low) & (sizes < high)
        if group.any():
            print(f"  {low:3} to {high:5}: {found_at_25[group].sum():4} of {group.sum():4} "
                  f"({found_at_25[group].mean():.0%})")

    if args.split == "b":
        print("mAP50 for each unseen sequence:")
        for sequence, (its_matches, total) in by_sequence.items():
            print(f"  {sequence}: {average_precision(its_matches, total):.3f} ({total} obstacles)")


if __name__ == "__main__":
    main()
