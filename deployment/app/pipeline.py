"""
The recognition pipeline (same logic as the original project):

  Vehicle image -> Model 1 (find plate) -> crop plate
                -> Model 2 (find characters) -> order characters -> plate text
"""

import numpy as np

from app.config import (CHAR_CONF, CHAR_IMGSZ, CROP_PADDING, DIGITS, LOW_CONF,
                        PLATE_CONF)
from app.plate_color import predict_plate_color
from app.utils import draw_character_boxes, draw_plate_box


# ----------------------------------------------------------------------
# 1) Detect the license plate (Model 1)
# ----------------------------------------------------------------------
def detect_plate(model, image_bgr):
    """
    Run the plate model on the full vehicle image.
    Returns (box, confidence) of the most confident plate, or (None, None).
    box = (x1, y1, x2, y2) in pixels of the original image.
    """
    result = model.predict(image_bgr, conf=PLATE_CONF, verbose=False)[0]

    if len(result.boxes) == 0:
        return None, None

    # If several plates are found, keep the one with the highest confidence
    confidences = result.boxes.conf.cpu().numpy()
    best = int(np.argmax(confidences))

    x1, y1, x2, y2 = result.boxes.xyxy[best].cpu().numpy().astype(int)
    return (int(x1), int(y1), int(x2), int(y2)), float(confidences[best])


# ----------------------------------------------------------------------
# 2) Crop the plate from the ORIGINAL image
# ----------------------------------------------------------------------
def crop_plate(image_bgr, box):
    """Cut the plate out of the original image (with a small padding)."""
    x1, y1, x2, y2 = box
    height, width = image_bgr.shape[:2]

    pad_x = int((x2 - x1) * CROP_PADDING)
    pad_y = int((y2 - y1) * CROP_PADDING)

    # max/min keep the crop inside the image
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(width, x2 + pad_x)
    y2 = min(height, y2 + pad_y)

    return image_bgr[y1:y2, x1:x2].copy()


# ----------------------------------------------------------------------
# 3) Detect the characters (Model 2)
# ----------------------------------------------------------------------
def detect_characters(model, plate_crop):
    """
    Run the character model on the cropped plate.
    Returns a list of dictionaries, one per detected character.
    """
    result = model.predict(
        plate_crop,
        conf=CHAR_CONF,
        imgsz=CHAR_IMGSZ,
        agnostic_nms=True,   # if two boxes overlap on one character, keep the best
        verbose=False,
    )[0]

    characters = []
    for box in result.boxes:
        class_id = int(box.cls[0])
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
        characters.append({
            "class_id": class_id,
            "char": result.names[class_id],       # name comes from the model
            "conf": float(box.conf[0]),
            "box": (int(x1), int(y1), int(x2), int(y2)),
            "x_center": (int(x1) + int(x2)) / 2,
            "y_center": (int(y1) + int(y2)) / 2,
            "is_digit": result.names[class_id] in DIGITS,
        })
    return characters


# ----------------------------------------------------------------------
# 4) Order the characters and build the final text
# ----------------------------------------------------------------------
def order_characters(characters):
    """
    Arrange the characters in Arabic reading order using their x positions.

    Rules used:
      - Arabic letters are read from RIGHT to LEFT.
      - Eastern Arabic digits are written from LEFT to RIGHT
        (the first digit of the number is the left-most one).
      - The plate is read right-to-left as a whole, so the group (letters or
        digits) that sits further to the right is read first.

    Returns (ordered_characters, final_text).
    """
    letters = [c for c in characters if not c["is_digit"]]
    digits = [c for c in characters if c["is_digit"]]

    # Sort each group by its x position
    letters.sort(key=lambda c: c["x_center"], reverse=True)   # right -> left
    digits.sort(key=lambda c: c["x_center"])                  # left -> right

    # Decide which group is read first (the one further to the right)
    if letters and digits:
        letters_x = sum(c["x_center"] for c in letters) / len(letters)
        digits_x = sum(c["x_center"] for c in digits) / len(digits)
        if letters_x > digits_x:
            ordered = letters + digits
        else:
            ordered = digits + letters
    else:
        ordered = letters + digits

    # Build the text: letters are separated by spaces, digits are joined
    letters_text = " ".join(c["char"] for c in ordered if not c["is_digit"])
    digits_text = "".join(c["char"] for c in ordered if c["is_digit"])

    if ordered and not ordered[0]["is_digit"]:
        final_text = (letters_text + " " + digits_text).strip()
    else:
        final_text = (digits_text + " " + letters_text).strip()

    return ordered, final_text


# ----------------------------------------------------------------------
# 5) The complete pipeline
# ----------------------------------------------------------------------
def make_result(status, message, plate=None, plate_text="", characters=None,
                confidence=None, warnings=None, plate_color=None):
    """Build the dictionary that the API sends back as JSON."""
    return {
        "status": status,            # success | incomplete | no_plate | no_characters
        "message": message,
        "plate": plate,              # plate box + confidence (or None)
        "plate_text": plate_text,
        "plate_color": plate_color,  # {"label", "confidence"} or None if unavailable
        "characters": characters or [],
        "confidence": confidence,
        "warnings": warnings or [],
    }


def run_pipeline(image_bgr, plate_model, chars_model, color_model=None):
    """
    Takes an OpenCV image (BGR) and runs the whole pipeline.
    Returns two things:
      1) result: a dictionary that can be sent as JSON
      2) images: a dictionary of OpenCV images (plate box, plate crop, character boxes)
    """
    images = {}

    # --- Step 1: detect the plate ---
    box, plate_conf = detect_plate(plate_model, image_bgr)
    if box is None:
        result = make_result("no_plate", "No license plate was detected in this image.")
        return result, images

    images["original_with_plate_box"] = draw_plate_box(image_bgr, box, plate_conf)
    plate_info = {
        "box": {"x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3]},
        "confidence": round(plate_conf, 4),
    }

    # --- Step 2: crop the plate from the original image ---
    plate_crop = crop_plate(image_bgr, box)
    images["plate_crop"] = plate_crop

    # --- Step 2b: predict the plate colour (optional: None if unavailable) ---
    plate_color = predict_plate_color(color_model, plate_crop)

    # --- Step 3: detect the characters on the crop ---
    characters = detect_characters(chars_model, plate_crop)
    if len(characters) == 0:
        result = make_result(
            "no_characters",
            "A plate was detected, but no characters were found on it.",
            plate=plate_info,
            confidence={"plate": round(plate_conf, 4)},
            plate_color=plate_color,
        )
        return result, images

    # --- Step 4: order the characters and build the text ---
    ordered, final_text = order_characters(characters)
    images["characters"] = draw_character_boxes(plate_crop, ordered)

    character_list = []
    for position, char in enumerate(ordered, start=1):
        x1, y1, x2, y2 = char["box"]
        character_list.append({
            "position": position,
            "character": char["char"],
            "type": "digit" if char["is_digit"] else "letter",
            "confidence": round(char["conf"], 4),
            "box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
        })

    # --- Step 5: confidence, warnings and status ---
    char_confs = [c["conf"] for c in ordered]
    confidence = {
        "plate": round(plate_conf, 4),
        "characters_average": round(float(np.mean(char_confs)), 4),
        "characters_lowest": round(min(char_confs), 4),
    }

    warnings = []
    if not any(c["is_digit"] for c in ordered):
        warnings.append("no digits were found")
    if not any(not c["is_digit"] for c in ordered):
        warnings.append("no letters were found")
    uncertain = [c["char"] for c in ordered if c["conf"] < LOW_CONF]
    if uncertain:
        warnings.append("low confidence for: " + " ".join(uncertain))
    # Characters on very different heights may mean a two-line plate
    heights = [c["box"][3] - c["box"][1] for c in ordered]
    y_values = [c["y_center"] for c in ordered]
    if max(y_values) - min(y_values) > 0.6 * np.mean(heights):
        warnings.append("characters are on different lines; the order may be wrong")

    if warnings:
        status = "incomplete"
        message = "Result may be INCOMPLETE or wrong: " + "; ".join(warnings) + "."
    else:
        status = "success"
        message = "Success: plate and all characters detected with good confidence."

    result = make_result(status, message, plate=plate_info, plate_text=final_text,
                         characters=character_list, confidence=confidence,
                         warnings=warnings, plate_color=plate_color)
    return result, images
