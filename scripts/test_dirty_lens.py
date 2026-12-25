"""Blur the Split B test frames, like a dirty lens, and see what drops.

    python scripts/test_dirty_lens.py

Used for the "failing quietly" scaling answer. Blur is only a rough stand-in for salt.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "service"))
sys.path.insert(0, str(ROOT / "scripts"))
from detector import Detector  # noqa: E402
from evaluate import match, read_labels  # noqa: E402

DATA = ROOT / "data" / "modd2"
detector = Detector(ROOT / "models")
names = (DATA / "b_test.txt").read_text().split()

print("blur | sharpness | boxes per frame | mean score | found")
for blur in (0, 1, 2, 3, 5):
    sharpness, scores, found, frames = [], [], [], 0
    for name in names:
        image = cv2.imread(str(DATA / name))
        if blur:
            image = cv2.GaussianBlur(image, (0, 0), blur)
        # Variance of the Laplacian: high when edges are crisp. Needs no labels.
        grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        sharpness.append(cv2.Laplacian(grey, cv2.CV_64F).var())
        boxes = np.array([list(b.values()) for b in detector.detect(image)]).reshape(-1, 5)
        scores += list(boxes[:, 4])
        frames += 1
        truth = read_labels(DATA / "labels" / f"{Path(name).stem}.txt",
                            image.shape[1], image.shape[0])
        found += list(match(boxes, truth)[1])
    print(f"{blur:4} | {np.median(sharpness):9.1f} | {len(scores) / frames:15.2f} | "
          f"{np.mean(scores):10.2f} | {sum(found)} of {len(found)}", flush=True)
