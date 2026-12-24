"""Convert MODD2 to YOLO format and build Split A and Split B.

    python scripts/prepare_modd2.py --src C:/RSKD/MODD2

Uses left camera images only and every 5th frame. Images and labels are stored
once in data/modd2; each split is a text file that lists image paths.
"""
import argparse
import json
import random
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.io import loadmat

WIDTH, HEIGHT = 1278, 958  # every rectified MODD2 frame has this size
ROOT = Path(__file__).parent.parent


def read_boxes(mat_path):
    """Return obstacle boxes as x, y, width, height in pixels."""
    obstacles = loadmat(mat_path, simplify_cells=True)["annotations"]["obstacles"]
    # A frame with one box is stored flat, and a frame with none is empty.
    return np.asarray(obstacles, dtype=float).reshape(-1, 4)


def to_yolo(boxes):
    """Pixel boxes -> 'class cx cy w h' lines, scaled to 0-1. One class: obstacle."""
    lines = []
    for x, y, w, h in boxes:
        x -= 1  # MATLAB counts pixels from 1, Python from 0
        y -= 1
        x1, y1 = max(x, 0), max(y, 0)
        x2, y2 = min(x + w, WIDTH), min(y + h, HEIGHT)
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        lines.append(
            f"0 {(x1 + x2) / 2 / WIDTH:.6f} {(y1 + y2) / 2 / HEIGHT:.6f} "
            f"{(x2 - x1) / WIDTH:.6f} {(y2 - y1) / HEIGHT:.6f}"
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True, help="folder holding both MODD2 folders")
    parser.add_argument("--out", default=str(ROOT / "data" / "modd2"))
    parser.add_argument("--every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    videos = Path(args.src) / "MODD2_video_data_rectified" / "video_data"
    labels = Path(args.src) / "MODD2_annotations_v2_rectified" / "annotationsV2_rectified"
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)

    def convert(job):
        image, name = job
        target = out / "images" / f"{name}.jpg"
        if not target.exists():
            shutil.copyfile(image, target)
        mat = labels / image.parent.parent.name / "ground_truth" / f"{image.stem}.mat"
        text = to_yolo(read_boxes(mat))
        (out / "labels" / f"{name}.txt").write_text(text)
        return len(text.splitlines())

    # Split B: whole sequences, chosen by hand in splits/split_b.json.
    split_b, box_count = {}, {}
    for part, sequences in json.loads((ROOT / "splits" / "split_b.json").read_text()).items():
        split_b[part] = []
        for sequence in sequences:
            frames = sorted((videos / sequence / "framesRectified").glob("*L.jpg"))[:: args.every]
            jobs = [(f, f"{sequence}_{f.stem}") for f in frames]
            with ThreadPoolExecutor(8) as pool:
                counts = list(pool.map(convert, jobs))
            names = [name for _, name in jobs]
            box_count.update(zip(names, counts))
            split_b[part] += names
            print(f"B {part:5} {sequence} {len(names):4} frames {sum(counts):5} boxes", flush=True)

    # Split A: the same frames, shuffled, with the same number in each part.
    everything = sorted(name for names in split_b.values() for name in names)
    random.Random(args.seed).shuffle(everything)
    split_a, start = {}, 0
    for part, names in split_b.items():
        split_a[part] = everything[start : start + len(names)]
        start += len(names)

    for letter, split in (("a", split_a), ("b", split_b)):
        for part, names in split.items():
            text = "".join(f"./images/{name}.jpg\n" for name in names)
            (out / f"{letter}_{part}.txt").write_text(text)
            (ROOT / "splits" / f"{letter}_{part}.txt").write_text(text)
            print(f"{letter.upper()} {part:5} {len(names):5} frames {sum(box_count[n] for n in names):6} boxes")
        (out / f"split_{letter}.yaml").write_text(
            f"train: {letter}_train.txt\nval: {letter}_val.txt\ntest: {letter}_test.txt\n"
            "names:\n  0: obstacle\n"
        )


if __name__ == "__main__":
    main()
