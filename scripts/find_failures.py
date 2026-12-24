"""Save the test frames where the served model does worst.

    python scripts/find_failures.py     -> pictures in failures/candidates/

Green = real obstacle, orange = model's box. Boxes are drawn 3 pixels outside.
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
OUT = ROOT / "failures" / "candidates"
OUT.mkdir(parents=True, exist_ok=True)
detector = Detector(ROOT / "models")

by_sequence = {}
for name in (DATA / "b_test.txt").read_text().split():
    image = cv2.imread(str(DATA / name))
    boxes = np.array([list(b.values()) for b in detector.detect(image, 0.25)]).reshape(-1, 5)
    truth = read_labels(DATA / "labels" / f"{Path(name).stem}.txt", image.shape[1], image.shape[0])
    correct, found = match(boxes, truth)
    missed = int((~found).sum())
    false_alarms = sum(1 for _, hit in correct if not hit)
    sequence, frame = Path(name).stem.rsplit("_", 1)
    by_sequence.setdefault(sequence, []).append((missed, false_alarms, frame, image, boxes, truth))

for sequence, rows in by_sequence.items():
    obstacles = sum(len(r[5]) for r in rows)
    print(f"{sequence}: {obstacles} obstacles, {sum(r[0] for r in rows)} missed, "
          f"{sum(r[1] for r in rows)} false alarms")
    worst_misses = sorted(rows, key=lambda r: -r[0])[:2]
    worst_alarms = sorted(rows, key=lambda r: -r[1])[:2]
    for kind, picks in (("missed", worst_misses), ("false_alarm", worst_alarms)):
        for missed, alarms, frame, image, boxes, truth in picks:
            if (missed if kind == "missed" else alarms) == 0:
                continue
            picture = image.copy()
            for group, colour in ((truth, (0, 220, 0)), (boxes[:, :4], (0, 140, 255))):
                for x1, y1, x2, y2 in group.round().astype(int):
                    cv2.rectangle(picture, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), colour, 2)
            text = f"{sequence} {frame}: {missed} missed, {alarms} false alarms"
            cv2.putText(picture, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.imwrite(str(OUT / f"{sequence}_{frame}_{kind}.jpg"), picture)
