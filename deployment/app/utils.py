"""Small helper functions: reading uploaded images, drawing boxes, encoding images."""

import base64

import cv2
import numpy as np

from app.config import LOW_CONF, RESPONSE_IMAGE_MAX_SIDE


# ----------------------------------------------------------------------
# Reading and sending images
# ----------------------------------------------------------------------
def decode_image(file_bytes):
    """
    Turn the raw bytes of an uploaded file into an OpenCV image (BGR).
    Returns None if the bytes are not a valid image.
    OpenCV already gives BGR, which is what Ultralytics expects for numpy images.
    """
    data = np.frombuffer(file_bytes, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def image_to_base64(image_bgr):
    """
    Convert an OpenCV image into a text string that the browser can show directly
    in an <img> tag ("data URL"). Big images are shrunk first to keep the JSON small.
    """
    height, width = image_bgr.shape[:2]
    biggest_side = max(height, width)
    if biggest_side > RESPONSE_IMAGE_MAX_SIDE:
        scale = RESPONSE_IMAGE_MAX_SIDE / biggest_side
        image_bgr = cv2.resize(image_bgr, (int(width * scale), int(height * scale)))

    success, buffer = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not success:
        raise ValueError("Could not encode the image.")
    return "data:image/jpeg;base64," + base64.b64encode(buffer).decode("ascii")


# ----------------------------------------------------------------------
# Drawing helpers
# ----------------------------------------------------------------------
def draw_plate_box(image_bgr, box, confidence):
    """Draw the green plate box on a copy of the original image."""
    output = image_bgr.copy()
    x1, y1, x2, y2 = box
    thickness = max(2, output.shape[1] // 300)
    cv2.rectangle(output, (x1, y1), (x2, y2), (0, 200, 0), thickness)
    label = f"plate {confidence:.0%}"
    cv2.putText(output, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                max(0.6, output.shape[1] / 1200), (0, 200, 0), thickness)
    return output


def draw_character_boxes(plate_crop, ordered_characters):
    """
    Draw each character box on the crop and write its reading position (1, 2, 3...).
    Numbers are used because OpenCV cannot draw Arabic text.
    Low-confidence characters are drawn in orange, the rest in green.
    """
    output = plate_crop.copy()
    font_scale = max(0.5, output.shape[0] / 150)

    for position, char in enumerate(ordered_characters, start=1):
        x1, y1, x2, y2 = char["box"]
        color = (0, 200, 0) if char["conf"] >= LOW_CONF else (0, 140, 255)
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        cv2.putText(output, str(position), (x1, max(15, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 2)
    return output
