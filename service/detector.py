"""ONNX obstacle detector.

The API and the evaluation script must both use this class, so that they
always produce the same boxes for the same image.
"""
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


class Detector:
    def __init__(self, model_dir, threads=0):
        model_dir = Path(model_dir)
        # model.json says which model this is and which classes count as obstacles.
        self.info = json.loads((model_dir / "model.json").read_text())
        self.class_ids = self.info["class_ids"]
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads  # 0 = use every CPU core
        self.session = ort.InferenceSession(
            str(model_dir / self.info["file"]), options, providers=["CPUExecutionProvider"]
        )
        model_input = self.session.get_inputs()[0]
        self.input_name = model_input.name
        self.size = model_input.shape[2]  # e.g. 640

    def detect(self, image, conf=0.25, iou=0.5):
        """image: BGR array from OpenCV. Returns a list of box dictionaries."""
        tensor, scale, pad_x, pad_y = self._prepare(image)
        output = self.session.run(None, {self.input_name: tensor})[0][0]

        # YOLO output is (4 + number of classes, candidates). Flip to one row each.
        rows = output.T
        scores = rows[:, 4:][:, self.class_ids].max(axis=1)
        keep = scores >= conf
        rows, scores = rows[keep], scores[keep]
        if len(rows) == 0:
            return []

        # Centre/size -> corners, then undo the padding and the resize.
        cx, cy, w, h = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]
        boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_x) / scale
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_y) / scale
        height, width = image.shape[:2]
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, width)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, height)

        return [
            {
                "x1": round(float(boxes[i, 0]), 1),
                "y1": round(float(boxes[i, 1]), 1),
                "x2": round(float(boxes[i, 2]), 1),
                "y2": round(float(boxes[i, 3]), 1),
                "score": round(float(scores[i]), 4),
            }
            for i in non_max_suppression(boxes, scores, iou)
        ]

    def _prepare(self, image):
        """Resize without stretching, pad to a square, convert to the model's format."""
        height, width = image.shape[:2]
        scale = min(self.size / height, self.size / width)
        new_w = max(1, round(width * scale))
        new_h = max(1, round(height * scale))
        pad_x, pad_y = (self.size - new_w) // 2, (self.size - new_h) // 2
        canvas = np.full((self.size, self.size, 3), 114, dtype=np.uint8)
        canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = cv2.resize(
            image, (new_w, new_h)
        )
        rgb = canvas[:, :, ::-1].astype(np.float32) / 255.0
        tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])
        return tensor, scale, pad_x, pad_y


def non_max_suppression(boxes, scores, iou_limit):
    """Keep the best box, drop others that overlap it too much, repeat."""
    order = scores.argsort()[::-1]
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    kept = []
    while len(order):
        best, rest = order[0], order[1:]
        kept.append(best)
        x1 = np.maximum(boxes[best, 0], boxes[rest, 0])
        y1 = np.maximum(boxes[best, 1], boxes[rest, 1])
        x2 = np.minimum(boxes[best, 2], boxes[rest, 2])
        y2 = np.minimum(boxes[best, 3], boxes[rest, 3])
        overlap = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        union = areas[best] + areas[rest] - overlap
        order = rest[overlap / np.maximum(union, 1e-9) <= iou_limit]
    return kept


def draw(image, boxes):
    """Return a copy of the image with the boxes drawn on it."""
    out = image.copy()
    for b in boxes:
        x1, y1, x2, y2 = (int(round(b[k])) for k in ("x1", "y1", "x2", "y2"))
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 140, 255), 2)
        cv2.putText(out, f"{b['score']:.2f}", (x1, max(14, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 140, 255), 2)
    return out
