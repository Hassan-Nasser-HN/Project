"""
Plate colour classification.

Two methods share this file: fixed rules (below, no training) and a trained
SVM (train_color_svm.py, uses band_features). classify() / classify_from_box()
use the SVM when models/plate_color_svm.joblib exists, else the rules.

Egyptian plates have a coloured upper band (the strip with "EGYPT مصر")
whose colour tells the vehicle type. This module crops the top 35% of a
detected plate, measures the band's colour and picks the nearest of the 8
official band colours.

The 8 colours and their meanings come from
  - Wikipedia, "Vehicle registration plates of Egypt" (Design and format)
  - Sada El Balad, elbalad.news/5714402 (Arabic names of the categories)
The RGB values are nominal printed colours, not learned from data.

How a colour is measured (all fixed rules, no learning):
  1. Upper band = top 35% of the plate box; 8% is trimmed off the left and
     right edges (frame, screws).
  2. White balance: the lower part of every Egyptian plate is white. Its
     brightest pixels show what "white" looks like under this photo's light
     (yellow street lamps, blue shade, a dark night photo...), so every
     channel of the band is scaled until that white looks neutral again.
     This is the standard "white patch" colour-constancy trick.
  3. The darkest 30% of band pixels are dropped (the black "EGYPT مصر"
     letters), and the median colour of the rest is the band colour.
  4. That colour is compared with the 8 reference colours using the CIE94
     colour-difference formula (in CIELAB space), which matches how
     different colours LOOK to people and forgives faded saturation more
     than a change of hue. Lightness counts half, because exposure varies a
     lot between photos (light vs dark blue still differ enough).

  5. Police check: police plates write "POLICE" in white on a navy band,
     all others write "EGYPT مصر" in black. A navy result is only kept if
     the band's writing is lighter than the band (shaded private plates
     otherwise look navy too).

Reference RGB values: nominal colour names from the sources above, set to
the printed shade (e.g. the "light blue" band is a medium, saturated blue).
"""

from pathlib import Path

import cv2
import numpy as np

BAND_FRACTION = 0.35          # top 35% of the plate = coloured band
SIDE_TRIM = 0.08              # ignore 8% at the left/right edges
LIGHTNESS_WEIGHT = 0.5
UNCERTAIN_BELOW = 0.15        # confidence under this -> flagged "uncertain"

# key, English colour, Arabic colour, vehicle type (EN), vehicle type (AR),
# printed shade(s) as RGB. One class can have several shades: the "light
# blue" band is printed anywhere from cyan to medium blue, over-exposed
# photos wash it out to a pale blue, and shade darkens it (35, 70, 140) -
# private plates are by far the most common, so a shaded mid-blue counts as
# private and only a truly navy band as police. A class's distance is that of its
# nearest shade.
PLATE_COLORS = [
    ("light_blue", "Light blue", "أزرق فاتح", "Private vehicle",           "ملاكي",
        [(35, 135, 220), (40, 190, 215), (25, 95, 185), (150, 205, 230),
         (35, 70, 140)]),
    ("orange",     "Orange",     "برتقالي",   "Taxi",                      "أجرة",          [(235, 120, 30)]),
    ("red",        "Red",        "أحمر",      "Truck / transport",         "نقل",           [(195, 30, 40)]),
    ("gray",       "Gray",       "رمادي",     "Bus / government",          "حكومة / أتوبيس", [(140, 140, 140)]),
    ("beige",      "Beige",      "بيج",       "Limousine / tourist bus",   "سياحة / ليموزين", [(210, 190, 150)]),
    ("green",      "Green",      "أخضر",      "Diplomatic",                "هيئة دبلوماسية", [(30, 135, 70)]),
    ("yellow",     "Yellow",     "أصفر",      "Unpaid customs (temporary)", "جمارك",        [(240, 200, 30)]),
    ("dark_blue",  "Dark blue",  "أزرق غامق", "Police",                    "شرطة",          [(20, 35, 95)]),
]


def _lab(rgb):
    """sRGB (0-255) -> CIELAB (L 0-100, a/b about -128..127)."""
    px = np.array([[rgb[::-1]]], dtype=np.float32) / 255.0      # as BGR
    return cv2.cvtColor(px, cv2.COLOR_BGR2LAB)[0, 0]


_REF_LAB = [[_lab(rgb) for rgb in c[5]] for c in PLATE_COLORS]
_KEYS = [c[0] for c in PLATE_COLORS]


def _distance(lab, ref):
    """CIE94 colour difference from a reference colour, with lightness
    weighted half (kL = 2). Unlike a straight Lab distance, CIE94 forgives
    differences in saturation more than differences in hue, the way people
    judge colours: a faded blue band at night is still "blue", not "gray"."""
    dL = lab[0] - ref[0]
    c_ref = np.hypot(ref[1], ref[2])
    c = np.hypot(lab[1], lab[2])
    dC = c - c_ref
    dH2 = max(0.0, (lab[1] - ref[1]) ** 2 + (lab[2] - ref[2]) ** 2 - dC ** 2)
    s_c, s_h = 1 + 0.045 * c_ref, 1 + 0.015 * c_ref
    return float(np.sqrt((LIGHTNESS_WEIGHT * dL) ** 2 + (dC / s_c) ** 2
                         + dH2 / s_h ** 2))


def band_and_body(plate):
    """Split a plate image (BGR) into its upper band and lower white part."""
    h, w = plate.shape[:2]
    x1, x2 = int(w * SIDE_TRIM), max(int(w * (1 - SIDE_TRIM)), int(w * SIDE_TRIM) + 1)
    band = plate[: max(1, int(round(h * BAND_FRACTION))), x1:x2]
    body = plate[int(h * 0.45):, x1:x2]          # below the band, small gap
    return band, body


def classify_plate_color(plate):
    """Classify the band colour of a plate image (BGR, cropped to the plate
    box - use classify_from_box for a box inside a bigger photo).

    Returns a dict:
        key, name, name_ar, meaning, meaning_ar   the chosen colour class
        rgb         measured band colour after white balance
        swatch      the class's nominal colour (RGB), for drawing
        uncertain   True when confidence < UNCERTAIN_BELOW
        confidence  0..1 - how much closer the best colour is than the
                    second best (low = the band is between two colours)
        ranking     all 8 classes with their distances, nearest first
    """
    band, body = band_and_body(plate)
    if band.size == 0 or body.size == 0:
        return None
    band = band.reshape(-1, 3).astype(np.float32)
    body = body.reshape(-1, 3).astype(np.float32)

    # 2. white balance from the brightest 25% of the white lower part
    bright = body.sum(axis=1)
    white = body[bright >= np.percentile(bright, 75)].mean(axis=0)
    gains = np.clip(235.0 / np.maximum(white, 1.0), 0.5, 4.0)
    band = np.clip(band * gains, 0, 255)

    # 3. drop the dark text pixels, take the median colour of the rest
    v = band.max(axis=1)
    colour_bgr = np.median(band[v >= np.percentile(v, 30)], axis=0)
    rgb = tuple(int(round(c)) for c in colour_bgr[::-1])

    # 4. nearest reference colour in CIELAB
    lab = _lab(rgb)
    dists = [min(_distance(lab, ref) for ref in shades) for shades in _REF_LAB]

    # 5. police check: police plates write "POLICE" in WHITE on the band,
    #    every other plate writes "EGYPT مصر" in BLACK. A shaded private
    #    plate can look navy, so "dark blue" is only kept when the band's
    #    writing is lighter than the band itself.
    note = None
    if int(np.argmin(dists)) == _KEYS.index("dark_blue"):
        g = band.mean(axis=1)                         # brightness per pixel
        p5, p50, p95 = np.percentile(g, [5, 50, 95])
        if (p50 - p5) > (p95 - p50):                  # writing is dark
            dists[_KEYS.index("dark_blue")] = float("inf")
            note = "dark writing on the band -> not a police plate"

    order = np.argsort(dists)
    best, second = order[0], order[1]
    key, name, name_ar, meaning, meaning_ar, _ = PLATE_COLORS[best]
    confidence = 1.0 - dists[best] / max(dists[second], 1e-6)
    if not np.isfinite(confidence):
        confidence = 0.0
    return {
        "key": key, "name": name, "name_ar": name_ar,
        "meaning": meaning, "meaning_ar": meaning_ar,
        "rgb": rgb,
        "swatch": PLATE_COLORS[best][5][0],      # nominal colour, for display
        "confidence": round(float(confidence), 3),
        "uncertain": bool(confidence < UNCERTAIN_BELOW),
        "ranking": [(PLATE_COLORS[i][0], round(dists[i], 1)) for i in order],
        "note": note,
    }


FEATURE_NAMES = (
    ["L_med", "a_med", "b_med", "L_p25", "a_p25", "b_p25", "L_p75", "a_p75",
     "b_p75", "chroma_med", "hue_cos", "hue_sin", "sat_med", "val_med"]
    + [f"hue_hist_{i}" for i in range(12)]
    + ["raw_L", "raw_a", "raw_b", "white_L", "white_a", "white_b",
       "dark_text_contrast", "light_text_contrast"]
    + [f"rule_dist_{c[0]}" for c in PLATE_COLORS])

# Feature subsets the SVM can be trained on (train_color_svm.py --features).
# "rule_dists" won the cross-validation comparison: with only ~15 examples
# of each rare colour, 8 meaningful numbers overfit less than 42.
FEATURE_SETS = {
    "rule_dists": [n for n in FEATURE_NAMES if n.startswith("rule_dist_")],
    "compact": [n for n in FEATURE_NAMES
                if n.split("_")[0] in ("L", "a", "b", "chroma", "white", "rule")
                or n in ("hue_cos", "hue_sin", "dark_text_contrast",
                         "light_text_contrast")],
    "all": list(FEATURE_NAMES),
}


def band_features(plate):
    """Fixed-length colour description of a plate's upper band, for the SVM.

    Uses the same band crop, white balance and text removal as the rules,
    then describes the band with 42 numbers instead of one median colour:
      - CIELAB median and 25th/75th percentiles (white-balanced)
      - median chroma, average hue direction (cos, sin), HSV saturation/value
      - a 12-bin hue histogram weighted by saturation
      - the band's Lab colour BEFORE white balance, and the white reference
        itself (lets the model learn when the white balance went wrong)
      - how much darker / lighter the band's writing is than the band
        (black "EGYPT" vs white "POLICE")
      - the rules' CIE94 distance to each of the 8 official colours
    Returns None if the crop is too small."""
    band, body = band_and_body(plate)
    if band.size == 0 or body.size == 0:
        return None
    band = band.reshape(-1, 3).astype(np.float32)
    body = body.reshape(-1, 3).astype(np.float32)

    bright = body.sum(axis=1)
    white = body[bright >= np.percentile(bright, 75)].mean(axis=0)
    gains = np.clip(235.0 / np.maximum(white, 1.0), 0.5, 4.0)
    balanced = np.clip(band * gains, 0, 255)

    v = balanced.max(axis=1)
    keep = balanced[v >= np.percentile(v, 30)]          # drop the dark text

    def to_lab(bgr):                                     # (N,3) BGR -> Lab
        return cv2.cvtColor(bgr.reshape(-1, 1, 3) / 255.0,
                            cv2.COLOR_BGR2LAB).reshape(-1, 3)

    lab = to_lab(keep.astype(np.float32))
    med, p25, p75 = (np.percentile(lab, q, axis=0) for q in (50, 25, 75))
    chroma = np.hypot(lab[:, 1], lab[:, 2])

    hsv = cv2.cvtColor(keep.reshape(-1, 1, 3).astype(np.uint8),
                       cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    ang = hsv[:, 0] * (2 * np.pi / 180.0)               # OpenCV hue is 0..179
    w = hsv[:, 1] / 255.0
    hue_cos = float((w * np.cos(ang)).sum() / max(w.sum(), 1e-6))
    hue_sin = float((w * np.sin(ang)).sum() / max(w.sum(), 1e-6))
    hist, _ = np.histogram(hsv[:, 0], bins=12, range=(0, 180), weights=w)
    hist = hist / max(hist.sum(), 1e-6)

    raw = to_lab(np.median(band, axis=0, keepdims=True))[0]
    white_lab = to_lab(white.reshape(1, 3).astype(np.float32))[0]
    g = balanced.mean(axis=1)
    p5, p50, p95 = np.percentile(g, [5, 50, 95])

    # the rules' knowledge: CIE94 distance of the band's median colour to
    # each of the 8 official colours (the SVM learns when to trust them)
    rgb = np.median(keep, axis=0)[::-1]
    lab_rgb = _lab(tuple(float(c) for c in rgb))
    rule_d = [min(_distance(lab_rgb, ref) for ref in shades) for shades in _REF_LAB]

    return np.concatenate([
        med, p25, p75, [np.median(chroma), hue_cos, hue_sin,
                        np.median(hsv[:, 1]), np.median(hsv[:, 2])],
        hist, raw, white_lab, [(p50 - p5) / 255.0, (p95 - p50) / 255.0],
        rule_d,
    ]).astype(np.float32)


MODEL_PATH = Path(__file__).resolve().parent / "models" / "plate_color_svm.joblib"
_svm = {"loaded": False, "model": None}


def _svm_model():
    """The trained SVM (train_color_svm.py), or None if it doesn't exist."""
    if not _svm["loaded"]:
        _svm["loaded"] = True
        if MODEL_PATH.is_file():
            import joblib
            saved = joblib.load(MODEL_PATH)
            _svm["model"] = saved["model"]
            _svm["columns"] = saved.get("columns", list(range(len(FEATURE_NAMES))))
    return _svm["model"]


def classify(plate):
    """Plate colour with the best available method: the trained SVM if
    models/plate_color_svm.joblib exists, otherwise the fixed rules.
    Same dict as classify_plate_color, plus "method" ("svm" or "rules")
    and, for the SVM, "confidence" = the SVM's probability for its answer."""
    result = classify_plate_color(plate)              # rules (always computed)
    if result is None:
        return None
    result["method"] = "rules"
    model = _svm_model()
    feats = band_features(plate) if model is not None else None
    if feats is None:
        return result
    proba = model.predict_proba(feats[None, _svm["columns"]])[0]
    order = np.argsort(proba)[::-1]
    key = model.classes_[order[0]]
    i = _KEYS.index(key)
    result.update({
        "key": key, "name": PLATE_COLORS[i][1], "name_ar": PLATE_COLORS[i][2],
        "meaning": PLATE_COLORS[i][3], "meaning_ar": PLATE_COLORS[i][4],
        "swatch": PLATE_COLORS[i][5][0],
        "confidence": round(float(proba[order[0]]), 3),
        "uncertain": bool(proba[order[0]] < 0.6),
        "ranking": [(model.classes_[j], round(float(proba[j]), 3)) for j in order],
        "rule_key": result["key"],
        "method": "svm",
    })
    return result


def classify_from_box(image, box):
    """Classify the plate inside box = (x1, y1, x2, y2) of a full photo.
    Uses the detector's box as-is (no margin), so the top 35% is the band."""
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    H, W = image.shape[:2]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return classify(image[y1:y2, x1:x2])
