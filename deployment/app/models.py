"""Loading the two YOLO models."""

from ultralytics import YOLO

from app.config import CHARS_MODEL_PATH, PLATE_MODEL_PATH


def load_models():
    """Load the plate model and the character model once, when the server starts."""
    plate_model = YOLO(str(PLATE_MODEL_PATH))
    chars_model = YOLO(str(CHARS_MODEL_PATH))
    return plate_model, chars_model
