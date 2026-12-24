"""Draw the labels on 20 random frames, to check them by eye.

    python scripts/check_labels.py      -> pictures in checks/
"""
import random
from pathlib import Path

import cv2

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data" / "modd2"
OUT = ROOT / "checks"
OUT.mkdir(exist_ok=True)

labels = sorted((DATA / "labels").glob("*.txt"))
for label in random.Random(1).sample(labels, 20):
    image = cv2.imread(str(DATA / "images" / f"{label.stem}.jpg"))
    height, width = image.shape[:2]
    lines = label.read_text().splitlines()
    for line in lines:
        _, cx, cy, w, h = map(float, line.split())
        x1, y1 = int((cx - w / 2) * width), int((cy - h / 2) * height)
        x2, y2 = int((cx + w / 2) * width), int((cy + h / 2) * height)
        # Drawn 3 pixels outside, so that tiny obstacles stay visible.
        cv2.rectangle(image, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), (0, 140, 255), 2)
    cv2.putText(image, f"{label.stem}  boxes: {len(lines)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.imwrite(str(OUT / f"{label.stem}.jpg"), image)
print(f"Saved 20 pictures in {OUT}")
