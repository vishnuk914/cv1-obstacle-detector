"""Train the detector on one split. Use identical settings for A and B.

    python scripts/train.py --split b
"""
import argparse
import os
from pathlib import Path

# Anaconda and PyTorch each bring their own copy of the OpenMP library, and
# Windows stops the program when both load ("OMP: Error #15"). This allows both.
# It is a workaround, so check the trained model on another computer too.
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from ultralytics import YOLO

ROOT = Path(__file__).parent.parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["a", "b"], required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch", type=int, default=16)
    # 0 loads images in the main process. Helper processes can hang on Windows.
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--out", default=str(ROOT / "runs"), help="where results are saved")
    args = parser.parse_args()

    YOLO("yolo11n.pt").train(
        data=str(ROOT / "data" / "modd2" / f"split_{args.split}.yaml"),
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        workers=args.workers,
        cache="ram",       # keep resized images in memory, so workers=0 stays fast
        plots=False,       # drawing charts is what loaded the second OpenMP copy
        patience=10,       # stop when validation has not improved for 10 epochs
        seed=42,
        project=str(Path(args.out).resolve()),
        name=f"{args.split}_{args.imgsz}",
        exist_ok=True,
    )


# Windows starts helper processes by importing this file again, so the
# training call must only run when the file is started directly.
if __name__ == "__main__":
    main()
