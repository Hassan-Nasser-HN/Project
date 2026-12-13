"""
Plate-colour dataset, step 1: list every labelled plate and pre-label it.

For every vehicle photo in prepared/plates_det (all splits) and every plate
box in its label file, this writes one row to labels/plate_color_index.csv:
the photo, the box in pixels, the split (same vehicle-ID split as the rest
of the project) and the rule-based guess from plate_color.py.

The guess is only a suggestion for the labelling app (label_colors.py);
the human label is what the SVM learns from.

Usage:
    python color_dataset.py
"""

import csv
from pathlib import Path

import cv2
import numpy as np

from plate_color import classify_from_box

HERE = Path(__file__).resolve().parent
DET = HERE / "prepared" / "plates_det"
OUT = HERE / "labels"                 # NOT inside prepared/ (that gets rebuilt)


def main():
    OUT.mkdir(exist_ok=True)
    rows = []
    for split in ("train", "val", "test"):
        for img_path in sorted((DET / "images" / split).iterdir()):
            lbl = DET / "labels" / split / (img_path.stem + ".txt")
            if not lbl.is_file():
                continue
            img = cv2.imdecode(np.fromfile(str(img_path), np.uint8),
                               cv2.IMREAD_COLOR)
            if img is None:                       # 2018.jpg can't be decoded
                print("skipped (unreadable):", img_path.name)
                continue
            H, W = img.shape[:2]
            for i, line in enumerate(lbl.read_text().split("\n")):
                if not line.strip():
                    continue
                _, xc, yc, w, h = map(float, line.split())
                box = (round((xc - w / 2) * W), round((yc - h / 2) * H),
                       round((xc + w / 2) * W), round((yc + h / 2) * H))
                guess = classify_from_box(img, box)
                rows.append([f"{img_path.stem}_{i}", f"{split}/{img_path.name}",
                             split, *box,
                             guess["key"] if guess else "",
                             guess["confidence"] if guess else 0])
    with open(OUT / "plate_color_index.csv", "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["plate_id", "image", "split", "x1", "y1", "x2", "y2",
                    "rule_guess", "rule_confidence"])
        w.writerows(rows)
    print(f"{len(rows)} plates written to {OUT / 'plate_color_index.csv'}")


if __name__ == "__main__":
    main()
