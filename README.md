# Obstacle detector for an unmanned boat

Finds obstacles on the water in images and short clips, using a small YOLO11n model that runs on an ordinary CPU.

**On video sequences it has never seen, the model scores 0.591 mAP50.** An untrained COCO model scores 0.219 on the same frames.

> **Dataset used: MODD2.** The MODD download server was not responding, and RSKD confirmed that MODD2, the newer dataset from the same lab, may be used instead. Scores here cannot be compared directly with MODD scores.

## Run it

    docker compose up

Open http://localhost:8080 and choose an image, or a clip of up to 20 seconds.

    curl -F "file=@photo.jpg" "http://localhost:8080/detect?conf=0.25"

| Address | Returns |
|---|---|
| `POST /detect` | List of boxes: x1, y1, x2, y2, score |
| `POST /detect/annotated` | JPEG with the boxes drawn |
| `POST /detect/video` | Boxes per frame, and `video_url` for the annotated clip |
| `GET /health` | Model name, version, readiness |

## Results

| Model | Split | mAP50 | ms per frame (CPU) |
|---|---|---|---|
| COCO baseline, no training | B | 0.219 | 41.9 |
| My model | A (random frames) | 0.807 | 43.0 |
| My model | B (whole sequences) | 0.591 | 43.2 |
| My model, ONNX | B (whole sequences) | 0.610 | 30.4 |

Measured on a laptop with an Intel Core i7-13620H, Windows. Median over 561 test frames, including resizing and box filtering.

**What the baseline cannot find.** At 0.25 confidence, the untrained model found none of the 348 obstacles under 16 pixels tall, and only 11 of the 131 between 16 and 32 pixels. COCO also has no buoy class, so its 'boat' class was never taught to find buoys.

**Why A is higher than B.** In Split A, the test frames come from the same videos as the training frames, often less than a second apart, so the model has already seen almost the same picture. In Split B, whole videos are kept out of training. I would give a customer **0.591**, because their boat will always be in scenes the model has not seen.

**How far to trust 0.591.** It combines only six unseen sequences, and their own scores differ a lot: from 0.145 to 1.000. The two sequences from `kope82`, a recording group never used in training, score 0.579 and 0.145. New waters can therefore be much harder than 0.591 suggests.

## What was odd about the data

- Most visible objects have a box, but some moored boats have none. Finding one of those counts as a false alarm.
- Half of the obstacles are under 12 pixels tall in a 958-pixel-high image.
- Two pairs of sequences are back-to-back parts of one video. I kept each pair on the same side of Split B.

## One decision and its cost

I resize images to 640 pixels, which keeps the model at about 30 ms per frame. The cost is small obstacles: a 12-pixel buoy shrinks to about 6. At 0.25 confidence, the model finds 79% of obstacles at least 32 pixels tall, but only 23% of those under 8 pixels.

## What still fails

Five failures from the Split B test set. The frames are shown in the video, because I could not confirm that MODD2 images may be re-shared. To draw them yourself, run `python scripts/find_failures.py`.

| Sequence | Frame | What happened | Likely cause | What I would try |
|---|---|---|---|---|
| kope67-00-00004500-00005050 | 00004871L | Tiny distant boats missed | They are only a few faint pixels, and shrink further at 640 | Train and run at a larger size, or in tiles |
| kope67-00-00004500-00005050 | 00004831L | False alarm in the sky | A dark speck, probably a bird, looks like a tiny distant boat | Ignore boxes well above the horizon |
| kope75-00-00013780-00014195 | 00013936L | Far boat missed | It is mostly hidden behind the driver's head | Track boats across frames, since it was visible earlier |
| kope82-00-00012030-00012700 | 00012086L | Buoy missed | The dark buoy overlaps the dark shore, with bright sky above | Add more backlit scenes to training |
| kope81-00-00019370-00019710 | 00019636L | Ship missed | Only a small part of it is in the picture | Add training crops with objects cut off at the edge |

**Ordinary boat photos.** The model learned MODD2's camera and colours closely, so it can miss boats in other kinds of photo. It finds the boat in `samples/boat.jpg` but none of those in `samples/missed_boats.jpg`, although the untrained COCO model finds four there. I would next try adding varied boat photos to the training data.

## Repeat the training

Download the rectified MODD2 video and annotations from [bborja/modd](https://github.com/bborja/modd), then:

    pip install -r scripts/requirements.txt -r service/requirements.txt
    python scripts/prepare_modd2.py --src PATH_TO_MODD2
    python scripts/check_labels.py
    python scripts/train.py --split b
    python scripts/evaluate.py --model runs/b_640/weights/best.pt --split b
    python scripts/export_model.py runs/b_640/weights/best.pt

`splits/` lists the sequences and frames in each part. `training_logs/` has the results of every epoch. Run the tests with `pip install pytest httpx`, then `pytest`.

## Credits

- **AI:** Claude wrote most of the code and helped draft this README. I trained the models, ran the measurements and tested the app in Docker.
- **Data:** MODD2, by Bovcon and others, University of Ljubljana.
- **Sample photos:** `boat.jpg` by Muhtelifane ([Pexels 33676458](https://www.pexels.com/photo/33676458/)) and `missed_boats.jpg` by Yevhenii Hrebinenko ([Pexels 25859424](https://www.pexels.com/photo/25859424/)), both made smaller.
- **Model:** YOLO11n and its COCO weights, by Ultralytics (AGPL-3.0).
