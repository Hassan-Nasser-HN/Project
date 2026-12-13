# DEPI ANPR: Egyptian Licence Plate Recognition

Reads Egyptian licence plates (Arabic letters and Arabic-Indic digits) from car photos and tells the vehicle type from the plate colour. Two YOLO11n models are fine-tuned on the public **EALPR** dataset, and an SVM classifies the colour of the plate's top band.

```
car photo ──► plate detector ──► plate crop ──► character detector ──► post-processing ──► "٩١٦٢ ص ب ف"
              (YOLO11n, 640)          │          (YOLO11n, 320, 27 classes)
                                      └──► top 35% of plate ──► colour SVM ──► "Light blue: Private vehicle"
```

## Results (test split, split by vehicle)

| | EALPR authors (Tiny-YOLOv3) | This project (YOLO11n) |
|---|---|---|
| Plate detection mAP@0.5 | 97.89% | **99.48%** |
| Character recognition mAP@0.5 | 92.46% | **98.8%** |
| Character accuracy | – | 99.36% |
| End-to-end: photo → exact plate text | – | **94.48%** |
| Plate colour (SVM, 5-fold cross-validation) | – | **98.3%** |
| Speed (RTX 3050 Laptop) | – | ~23 ms per photo |

[RESULTS.md](RESULTS.md) has the full comparison, the error analysis and the limitations.

## File structure

```
desktop app/
├── README.md                     this file
├── RESULTS.md                    full results, comparison with the EALPR paper, limitations
├── requirements.txt              Python packages
├── .gitignore                    keeps the dataset and large outputs out of git
│
│   ── plate text ──────────────────────────────────────────────────────────────
├── prepare_dataset.py            step 0: check the EALPR files and split them by vehicle ID -> prepared/
├── train_plate_detector.py       step 1: train and test the plate detector
├── train_char_detector.py        step 2: train and test the character detector
├── eval_char_recognizer.py       step 2: character and whole-plate accuracy on plate crops
├── plate_reader.py               steps 3-4: post-processing and the full pipeline (PlateReader, CLI)
├── eval_pipeline.py              step 5: end-to-end accuracy on vehicle photos
│
│   ── plate colour ────────────────────────────────────────────────────────────
├── plate_color.py                top 35% band -> one of 8 official colours -> vehicle type (SVM, with rules as fallback)
├── color_dataset.py              lists every plate box with the rules' guess -> labels/plate_color_index.csv
├── label_colors.py               labelling app for the band colours -> labels/plate_colors.csv
├── train_color_svm.py            trains and tests the colour SVM -> models/plate_color_svm.joblib
├── labels/
│   ├── plate_color_index.csv     every plate box and the rules' guess
│   └── plate_colors.csv          hand-checked colour labels (2,137 plates)
├── models/
│   └── plate_color_svm.joblib    TRAINED COLOUR SVM
│
│   ── app ─────────────────────────────────────────────────────────────────────
├── plate_gui.py                  desktop app: open a photo, read the plate and its colour
│
└── runs/
    ├── plates_det/yolo11n/weights/best.pt   TRAINED PLATE DETECTOR
    └── chars_det/yolo11n/weights/best.pt    TRAINED CHARACTER DETECTOR
```

The scripts create these folders when you run them (they are not in git):
- `EALPR-master/`: the dataset, which you download separately
- `prepared/`: built by `prepare_dataset.py`
- the other `runs/` outputs: training curves, evaluation reports and annotated photos

## How the files fit together

| File | What it does | Output |
|---|---|---|
| `prepare_dataset.py` | Checks and pairs the EALPR files, drops broken labels, and splits the data 70/15/15 **by vehicle ID**, so no car appears in two splits | `prepared/plates_det`, `prepared/chars_det`, `prepared/report.txt` |
| `train_plate_detector.py` | Fine-tunes YOLO11n (COCO-pretrained) to find plates in car photos | `runs/plates_det/yolo11n/weights/best.pt` |
| `train_char_detector.py` | Fine-tunes YOLO11n to find the 27 character classes on plate crops | `runs/chars_det/yolo11n/weights/best.pt` |
| `eval_char_recognizer.py` | Measures how many characters and whole plates are read correctly | summary, per-plate CSV, confusion matrix |
| `plate_reader.py` | Full pipeline: detect the plate → crop it → detect the characters → post-process → classify the colour | plate text, validity, confidences, colour |
| `eval_pipeline.py` | End-to-end test on whole photos (the plate comes from the detector, not from the labels) | `runs/pipeline/eval_*/summary.txt` |
| `plate_color.py` | White-balances the top band, ignores the dark text pixels, and classifies the colour with the SVM (or with CIE94 colour-distance rules if the SVM file is missing) | colour name, vehicle type (English and Arabic), confidence |
| `color_dataset.py` / `label_colors.py` | Build the colour labels: the rules make a first guess and a person checks each plate | `labels/*.csv` |
| `train_color_svm.py` | RBF SVM on 8 colour-distance features, tuned with grouped 5-fold cross-validation | `models/plate_color_svm.joblib`, `runs/plate_color/report.txt` |
| `plate_gui.py` | Tkinter desktop app | – |

### Post-processing rules (`plate_reader.py`)
1. Sort the character boxes left to right.
2. Read the digits left to right and the letters right to left.
3. Fix the أ / ١ confusion using the best split between digits and letters.
4. If there are more than 4 digits or 3 letters, drop the least confident extras.
5. Check the format: 1–4 digits and 1–3 letters.

### Plate colours

| Band | Vehicle type | Band | Vehicle type |
|---|---|---|---|
| Light blue | Private | Gray | Bus / government |
| Orange | Taxi | Beige | Limousine / tourist bus |
| Red | Truck | Green | Diplomatic |
| Dark blue | Police | Yellow | Unpaid customs |

## Quick start (uses the trained models)

```bash
cd "desktop app"
pip install -r requirements.txt
python plate_gui.py                    # desktop app
python plate_reader.py path/to/car.jpg # command line
```

From Python:

```python
from plate_reader import PlateReader
reader = PlateReader()
for plate in reader.read("car.jpg"):
    print(plate["text"], plate["valid"], plate["color"])
```

## Reproduce the training

1. Download the EALPR dataset (Youssef et al., ACIRS 2022). Put it in `desktop app/EALPR-master/`, which must contain the folders `EALPR Vechicles dataset`, `EALPR- Plates dataset` and `EALPR- LP characters dataset`. The dataset is not in this repository.
2. Run:

```bash
python prepare_dataset.py
python train_plate_detector.py        # ~55 min on an RTX 3050 Laptop
python train_char_detector.py         # ~10 min
python eval_char_recognizer.py --weights runs/chars_det/yolo11n/weights/best.pt
python eval_pipeline.py
python train_color_svm.py             # < 1 min, uses labels/plate_colors.csv
```

On Windows with 16 GB of RAM, keep `--workers` at 1. Each data-loader worker is a separate process that loads PyTorch again and needs about 1–1.5 GB.

## Key decisions

- **Transfer learning.** Both detectors start from COCO-pretrained `yolo11n.pt`, which Ultralytics downloads automatically.
- **No horizontal flipping.** Mirrored Arabic characters never appear on real plates, so flipping is turned off. Rotation is limited to ±5°.
- **Split by vehicle.** No car appears in more than one split, so the test score is honest.
- **Label cleaning.** 28 plates with incomplete character labels and one zero-size box were excluded. Urdu heh (U+06BE) is normalised to ه.
- **Known limitation.** The digit ٠ never appears in EALPR, so the models can't read it.

## Dataset citation

```
@INPROCEEDINGS{9845514,
  author={Youssef, Ahmed Ramadan and Sayed, Fawzya Ramadan and Ali, Abdelmgeid Ameen},
  booktitle={2022 7th Asia-Pacific Conference on Intelligent Robot Systems (ACIRS)},
  title={A New Benchmark Dataset for Egyptian License Plate Detection and Recognition},
  year={2022}, pages={106-111}, doi={10.1109/ACIRS55390.2022.9845514}}
```
