# Obstacle detector for an unmanned boat

Finds obstacles on the water in images and short clips. The model was trained and tested on **MODD2**, not MODD: the MODD download server was not responding while I worked on this.

## Run

    docker compose up

Open http://localhost:8080

## API

    curl -F "file=@photo.jpg" "http://localhost:8080/detect?conf=0.25"

| Address | Returns |
|---|---|
| `POST /detect` | List of boxes: x1, y1, x2, y2, score |
| `POST /detect/annotated` | JPEG with the boxes drawn |
| `POST /detect/video` | Boxes per frame and `video_url` for the annotated clip |
| `GET /health` | Model name, version, readiness |

## Swap the model

Replace `models/model.onnx`, edit `models/model.json`, then run `docker compose up --build`.
A model trained on one obstacle class needs `"class_ids": [0]`.

## Results

| Model | Split | mAP50 | ms per frame (CPU) |
|---|---|---|---|
| COCO baseline, no training | B | 0.219 | 41.9 |
| Trained model | A (random frames) | 0.807 | 43.0 |
| Trained model | B (whole sequences) | 0.591 | 43.2 |
| Trained model, ONNX | B (whole sequences) | 0.610 | 30.4 |

Measured on: laptop CPU (13th Gen Intel(R) Core(TM) i7-13620H), Windows, 1278 x 958 images resized to 640. Median over 561 test frames, including resizing and box filtering.

## Data, one decision and its cost, what still fails

TODO

## Tests

    pip install -r service/requirements.txt pytest httpx
    pytest

## Credits

YOLO11n and its COCO weights are by Ultralytics (AGPL-3.0). AI tools used: TODO
