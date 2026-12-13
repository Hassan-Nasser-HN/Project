"""
Train an SVM to classify the plate's upper-band colour (8 classes).

Needs the hand-checked labels from label_colors.py (labels/plate_colors.csv).

What it does
  1. Describes each labelled plate's band with colour features
     (plate_color.band_features, 42 numbers). By default the SVM only uses
     the 8 distances to the official colours (--features rule_dists): with
     ~15 examples per rare colour this overfit least in cross-validation.
  2. Uses the project's vehicle-ID split: train + val plates are used to
     train and tune, TEST plates are only used once at the end.
  3. Augmentation for the training plates only: the box is shifted/resized a
     little (4 extra copies, edges moved by up to 6%), because at run time the
     box comes from the detector, which is never pixel-identical to the label.
  4. Model: standardise features -> SVM with an RBF kernel.
     class_weight="balanced" makes rare colours (taxi, truck...) count as
     much as the ~90% private plates. C and gamma are chosen by 5-fold
     cross-validation, grouped by vehicle so copies of one car never sit in
     both the training and the checking fold.
  5. Reports accuracy, balanced accuracy, macro-F1 and the confusion matrix on
     the TEST plates, for the SVM and for the old rule-based method, and saves
     the model to models/plate_color_svm.joblib (used by plate_reader.py).

Usage:
    python train_color_svm.py
    python train_color_svm.py --labels some_other_labels.csv   (testing)
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score)
from sklearn.model_selection import (GridSearchCV, StratifiedGroupKFold,
                                     cross_val_predict)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from plate_color import (FEATURE_NAMES, FEATURE_SETS, PLATE_COLORS, band_features,
                         classify_plate_color)

HERE = Path(__file__).resolve().parent
INDEX = HERE / "labels" / "plate_color_index.csv"
IMAGES = HERE / "prepared" / "plates_det" / "images"
MODEL = HERE / "models" / "plate_color_svm.joblib"
OUT = HERE / "runs" / "plate_color"
KEYS = [c[0] for c in PLATE_COLORS]
N_JITTER, JITTER = 4, 0.06


def crop(img, box):
    x1, y1, x2, y2 = box
    H, W = img.shape[:2]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
    return img[y1:y2, x1:x2] if x2 - x1 > 4 and y2 - y1 > 4 else None


def jittered(box, rng):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    d = rng.uniform(-JITTER, JITTER, 4)
    return (round(x1 + d[0] * w), round(y1 + d[1] * h),
            round(x2 + d[2] * w), round(y2 + d[3] * h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, default=HERE / "labels" / "plate_colors.csv")
    ap.add_argument("--features", default="rule_dists", choices=list(FEATURE_SETS),
                    help="which band features the SVM uses (default: the 8 "
                         "distances to the official colours - best in "
                         "cross-validation, see RESULTS.md)")
    args = ap.parse_args()
    cols = [FEATURE_NAMES.index(n) for n in FEATURE_SETS[args.features]]
    print(f"feature set '{args.features}': {len(cols)} features")

    with open(args.labels, encoding="utf-8-sig") as f:   # also OK if saved by Excel
        labels = {r["plate_id"]: r["label"] for r in csv.DictReader(f)}
    with open(INDEX, encoding="utf-8") as f:
        index = [r for r in csv.DictReader(f)
                 if labels.get(r["plate_id"], "unknown") in KEYS]
    print(f"labelled plates usable for training/testing: {len(index)} "
          f"({sum(1 for v in labels.values() if v == 'unknown')} marked "
          f"'can't tell' are left out)")

    rng = np.random.default_rng(42)
    X, y, groups, is_test, rule_pred, is_orig = [], [], [], [], [], []
    cache = {}
    for r in index:
        if r["image"] not in cache:
            cache = {r["image"]: cv2.imdecode(np.fromfile(
                str(IMAGES / r["image"]), np.uint8), cv2.IMREAD_COLOR)}
        img = cache[r["image"]]
        box = tuple(int(r[k]) for k in ("x1", "y1", "x2", "y2"))
        test = r["split"] == "test"
        boxes = [box] + ([] if test else [jittered(box, rng) for _ in range(N_JITTER)])
        for k, b in enumerate(boxes):
            plate = crop(img, b)
            feats = band_features(plate) if plate is not None else None
            if feats is None:
                continue
            X.append(feats)
            y.append(labels[r["plate_id"]])
            groups.append(r["image"].split("/")[1].split(".")[0])   # vehicle id
            is_test.append(test)
            is_orig.append(k == 0)                  # the real box, not a jittered copy
            rule_pred.append(classify_plate_color(plate)["key"] if k == 0 else None)

    X, y, groups = np.array(X)[:, cols], np.array(y), np.array(groups)
    is_test, is_orig = np.array(is_test), np.array(is_orig)
    rule_pred = np.array(rule_pred, dtype=object)
    tr, te = ~is_test, is_test

    # classes that can be learned: need at least 2 training vehicles
    counts = Counter(y[tr])
    print("training samples per colour (incl. jittered copies):",
          dict(sorted(counts.items(), key=lambda kv: -kv[1])))
    missing = [k for k in KEYS if counts[k] == 0]
    if missing:
        print("WARNING - no training examples, the SVM cannot predict:", missing)

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    search = GridSearchCV(
        make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced",
                                            probability=True, random_state=42)),
        {"svc__C": [1, 3, 10, 30, 100, 300],
         "svc__gamma": ["scale", 0.003, 0.01, 0.03, 0.1, 0.3]},
        scoring="f1_macro", cv=cv, n_jobs=1)
    search.fit(X[tr], y[tr], groups=groups[tr])
    model = search.best_estimator_
    print("best settings:", search.best_params_,
          f"(cross-validated macro-F1 {search.best_score_:.3f})")

    # ---- test split: SVM vs the rule-based classifier ------------------------
    y_te = y[te]
    svm_pred = model.predict(X[te])
    rules = rule_pred[te].astype(str)
    present = [k for k in KEYS if k in set(y_te) | set(svm_pred) | set(rules)]

    def summary(name, pred):
        return (f"{name:12s} accuracy {accuracy_score(y_te, pred):.2%}   "
                f"balanced accuracy {balanced_accuracy_score(y_te, pred):.2%}   "
                f"macro-F1 {f1_score(y_te, pred, labels=sorted(set(y_te)), average='macro', zero_division=0):.3f}")

    L = ["Plate colour classification - TEST split (vehicles never used in training)",
         f"test plates: {len(y_te)}   colours present: "
         + ", ".join(f"{k} {n}" for k, n in Counter(y_te).most_common()), "",
         summary("SVM", svm_pred), summary("Rules (old)", rules), "",
         f"SVM settings: {search.best_params_}, trained on {tr.sum()} samples "
         f"({N_JITTER} jittered copies per training plate)", "",
         "SVM per-class results:",
         classification_report(y_te, svm_pred, labels=present, zero_division=0),
         "SVM confusion matrix (rows = true, columns = predicted):",
         "            " + " ".join(f"{k[:6]:>7}" for k in present)]
    cm = confusion_matrix(y_te, svm_pred, labels=present)
    L += [f"{k[:10]:>11} " + " ".join(f"{v:>7}" for v in row) for k, row in zip(present, cm)]
    L += ["", "Rules confusion matrix:"]
    cm_r = confusion_matrix(y_te, rules, labels=present)
    L += [f"{k[:10]:>11} " + " ".join(f"{v:>7}" for v in row) for k, row in zip(present, cm_r)]
    if missing:
        L += ["", "Colours with NO training examples (the SVM cannot output them): "
              + ", ".join(missing)]
    # ---- cross-validation over ALL labelled plates ---------------------------
    # The test split holds only a few taxis/trucks, so as a second, steadier
    # estimate every plate is predicted once by a model that never saw its
    # vehicle (5 folds grouped by vehicle; jittered copies stay with their
    # plate). Only the real boxes are scored.
    oof = cross_val_predict(
        make_pipeline(StandardScaler(), SVC(
            kernel="rbf", class_weight="balanced", random_state=42,
            C=search.best_params_["svc__C"], gamma=search.best_params_["svc__gamma"])),
        X, y, groups=groups, cv=cv)
    y_o, svm_o, rule_o = y[is_orig], oof[is_orig], rule_pred[is_orig].astype(str)
    present_all = [k for k in KEYS if k in set(y_o) | set(svm_o) | set(rule_o)]

    def summary_all(name, pred):
        return (f"{name:12s} accuracy {accuracy_score(y_o, pred):.2%}   "
                f"balanced accuracy {balanced_accuracy_score(y_o, pred):.2%}   "
                f"macro-F1 {f1_score(y_o, pred, labels=sorted(set(y_o)), average='macro', zero_division=0):.3f}")

    L += ["", "=" * 70,
          f"5-fold cross-validation over ALL {len(y_o)} labelled plates "
          "(grouped by vehicle)",
          summary_all("SVM", svm_o), summary_all("Rules (old)", rule_o), "",
          "Per colour - recall (share of that colour read correctly):",
          f"  {'colour':11s} {'plates':>6} {'SVM':>8} {'Rules':>8}"]
    for k in present_all:
        m = y_o == k
        if m.sum():
            L.append(f"  {k:11s} {m.sum():>6} {np.mean(svm_o[m] == k):>8.1%} "
                     f"{np.mean(rule_o[m] == k):>8.1%}")
    for title, pred in (("SVM", svm_o), ("Rules", rule_o)):
        L += ["", f"{title} cross-validation confusion matrix (rows = true):",
              "            " + " ".join(f"{k[:6]:>7}" for k in present_all)]
        cmx = confusion_matrix(y_o, pred, labels=present_all)
        L += [f"{k[:10]:>11} " + " ".join(f"{v:>7}" for v in row)
              for k, row in zip(present_all, cmx)]
    report = "\n".join(L) + "\n"

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.txt").write_text(report, encoding="utf-8")
    print("\n" + report)

    # ---- final model: refit on ALL labelled plates for use in the pipeline ---
    final = make_pipeline(StandardScaler(), SVC(
        kernel="rbf", class_weight="balanced", probability=True, random_state=42,
        C=search.best_params_["svc__C"], gamma=search.best_params_["svc__gamma"]))
    final.fit(X, y)
    MODEL.parent.mkdir(exist_ok=True)
    joblib.dump({"model": final, "feature_set": args.features,
                 "features": [FEATURE_NAMES[i] for i in cols], "columns": cols,
                 "classes": list(final.classes_)}, MODEL)
    print(f"Saved the model (refit on train + val + test) to {MODEL}")


if __name__ == "__main__":
    main()
