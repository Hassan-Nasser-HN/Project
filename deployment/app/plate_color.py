"""
Plate colour classification with the SVM saved in models/plate_color_svm.joblib.

The colour step is OPTIONAL: if the model cannot be loaded, or anything goes wrong
while predicting, the functions below return None and the normal plate recognition
keeps working.

What the SVM expects (read from the model file itself):
  - a scikit-learn Pipeline (StandardScaler -> SVC, RBF kernel, with probabilities)
  - 8 input numbers, in this order (the file's "features" list):
      rule_dist_light_blue, rule_dist_orange, rule_dist_red, rule_dist_gray,
      rule_dist_beige, rule_dist_green, rule_dist_yellow, rule_dist_dark_blue
    i.e. the distance between the plate's colour and 8 reference colours
  - output classes: beige, gray, light_blue, orange, red, yellow
"""

import logging

import joblib
import numpy as np
import cv2
from app.config import COLOR_MODEL_PATH

logger = logging.getLogger("plate_api")

# Short text explaining why colour is unavailable (None when everything is fine).
# It is shown by GET /api/health so the reason is visible without reading the console.
LOAD_PROBLEM = None


# ----------------------------------------------------------------------
# !!! THE ONE PART THAT STILL NEEDS YOUR TRAINING CODE !!!
# ----------------------------------------------------------------------

def extract_color_features(plate_crop_bgr, feature_names):
    """
    Extract the 8 CIE94 colour-distance features expected by the SVM.
    Input image must be an OpenCV BGR plate crop.
    """

    if plate_crop_bgr is None or plate_crop_bgr.size == 0:
        raise ValueError("Empty plate crop")

    # Official reference colours (RGB)
    reference_colors = {
        "light_blue": [
            (35, 135, 220), (40, 190, 215), (25, 95, 185),
            (150, 205, 230), (35, 70, 140)
        ],
        "orange": [(235, 120, 30)],
        "red": [(195, 30, 40)],
        "gray": [(140, 140, 140)],
        "beige": [(210, 190, 150)],
        "green": [(30, 135, 70)],
        "yellow": [(240, 200, 30)],
        "dark_blue": [(20, 35, 95)],
    }

    # Convert RGB reference colour to CIELAB
    def to_lab(rgb):
        pixel = np.array([[rgb[::-1]]], dtype=np.float32) / 255.0
        return cv2.cvtColor(pixel, cv2.COLOR_BGR2LAB)[0, 0]

    # CIE94 colour distance
    def color_distance(lab, ref):
        dL = lab[0] - ref[0]

        c_ref = np.hypot(ref[1], ref[2])
        c = np.hypot(lab[1], lab[2])

        dC = c - c_ref

        dH2 = max(
            0.0,
            (lab[1] - ref[1]) ** 2
            + (lab[2] - ref[2]) ** 2
            - dC ** 2
        )

        s_c = 1 + 0.045 * c_ref
        s_h = 1 + 0.015 * c_ref

        return float(np.sqrt(
            (0.5 * dL) ** 2
            + (dC / s_c) ** 2
            + dH2 / (s_h ** 2)
        ))

    h, w = plate_crop_bgr.shape[:2]

    if h < 4 or w < 4:
        raise ValueError("Plate crop is too small")

    # 1. Take the upper 35% (coloured band)
    x1 = int(w * 0.08)
    x2 = max(int(w * 0.92), x1 + 1)

    band = plate_crop_bgr[:max(1, int(round(h * 0.35))), x1:x2]
    body = plate_crop_bgr[int(h * 0.45):, x1:x2]

    if band.size == 0 or body.size == 0:
        raise ValueError("Invalid plate band or body")

    band = band.reshape(-1, 3).astype(np.float32)
    body = body.reshape(-1, 3).astype(np.float32)

    # 2. White balance using the brightest 25% of the white body
    brightness = body.sum(axis=1)
    white = body[brightness >= np.percentile(brightness, 75)].mean(axis=0)

    gains = np.clip(235.0 / np.maximum(white, 1.0), 0.5, 4.0)
    band = np.clip(band * gains, 0, 255)

    # 3. Remove dark lettering and calculate median colour
    v = band.max(axis=1)
    keep = band[v >= np.percentile(v, 30)]

    if len(keep) == 0:
        raise ValueError("No usable colour pixels found")

    measured_rgb = np.median(keep, axis=0)[::-1]
    measured_rgb = tuple(float(c) for c in measured_rgb)

    measured_lab = to_lab(measured_rgb)

    # 4. Calculate distances in the exact feature order expected by the SVM
    features = []

    for feature_name in feature_names:
        prefix = "rule_dist_"

        if not feature_name.startswith(prefix):
            raise ValueError(f"Unknown colour feature: {feature_name}")

        color_name = feature_name[len(prefix):]

        if color_name not in reference_colors:
            raise ValueError(f"Unknown reference colour: {color_name}")

        distances = [
            color_distance(measured_lab, to_lab(ref))
            for ref in reference_colors[color_name]
        ]

        features.append(min(distances))

    if len(features) != 8:
        raise ValueError(f"Expected 8 features, got {len(features)}")

    return features



# ----------------------------------------------------------------------
# Loading and predicting
# ----------------------------------------------------------------------
def load_color_model():
    """
    Load the colour SVM once at startup.
    Returns a dictionary, or None if the file is missing or unreadable.
    """
    global LOAD_PROBLEM
    LOAD_PROBLEM = None   # reset, then fill in if something goes wrong

    try:
        bundle = joblib.load(COLOR_MODEL_PATH)
        model = bundle["model"]
        feature_names = list(bundle["features"])
        if model.n_features_in_ != len(feature_names):
            raise ValueError("the model and its feature list do not match")
        classes = [str(name) for name in model.classes_]
    except Exception as error:
        LOAD_PROBLEM = f"{type(error).__name__}: {error}"
        # For import problems (for example a DLL blocked by Windows), Python tells us
        # which module and which file failed. Log them clearly.
        details = ""
        if isinstance(error, ImportError):
            details = f" | failing module: {error.name} | failing file: {error.path}"
            LOAD_PROBLEM += f" (module {error.name})"
        # exc_info=True prints the full traceback = the chain of imports that led to the failure
        logger.warning("Plate colour model NOT loaded: %s%s. Colour is disabled; "
                       "plate recognition is not affected. Run `python diagnose.py` for details.",
                       LOAD_PROBLEM, details, exc_info=True)
        return None

    color = {"model": model, "features": feature_names, "classes": classes, "ready": True}

    # Check once whether the feature extraction code exists (so we do not fail on every request)
    try:
        extract_color_features(np.zeros((32, 32, 3), dtype=np.uint8), feature_names)
    except NotImplementedError as error:
        color["ready"] = False
        LOAD_PROBLEM = str(error)
        logger.warning("Plate colour model loaded, but colour is DISABLED: %s", error)
    except Exception:
        pass   # a dummy image may fail for other reasons; real images are handled per request

    return color


def predict_plate_color(color, plate_crop_bgr):
    """
    Predict the colour of the cropped plate.
    Returns {"label": "light_blue", "confidence": 0.93} or None if unavailable.
    """
    if color is None or not color["ready"]:
        return None

    try:
        values = extract_color_features(plate_crop_bgr, color["features"])
        features = np.asarray(values, dtype=float).reshape(1, -1)
        if features.shape[1] != len(color["features"]) or not np.all(np.isfinite(features)):
            raise ValueError("invalid colour features")

        model = color["model"]
        label = str(model.predict(features)[0])
        probabilities = model.predict_proba(features)[0]
        confidence = float(probabilities[color["classes"].index(label)])
        return {"label": label, "confidence": round(confidence, 4)}
    except Exception:
        logger.exception("Plate colour prediction failed; continuing without colour")
        return None
