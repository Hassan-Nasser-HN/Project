"""
Settings used by the whole project.
Model files stay in the same place as before: project/models/
"""

from pathlib import Path

# project/ folder (this file is project/app/config.py, so we go up two levels)
BASE_DIR = Path(__file__).resolve().parent.parent

PLATE_MODEL_PATH = BASE_DIR / "models" / "plates_det.pt"
CHARS_MODEL_PATH = BASE_DIR / "models" / "chars_det.pt"
STATIC_DIR = BASE_DIR / "static"

# ----- Recognition settings -----
PLATE_CONF = 0.25      # minimum confidence to accept a plate
CHAR_CONF = 0.25       # minimum confidence to accept a character
LOW_CONF = 0.50        # characters below this are reported as "uncertain"
CHAR_IMGSZ = 320       # chars_det.pt was trained on 320x320 images
CROP_PADDING = 0.03    # add 3% around the plate so edge characters are not cut

# The 10 Eastern Arabic digits. Every other class of the character model
# is an Arabic letter. (The class names themselves come from the model.)
DIGITS = "٠١٢٣٤٥٦٧٨٩"

# ----- API settings -----
MAX_UPLOAD_BYTES = 10 * 1024 * 1024   # reject uploads bigger than 10 MB
RESPONSE_IMAGE_MAX_SIDE = 1280        # images sent back in the JSON are shrunk to this size

# ----- Plate colour model (SVM) -----
COLOR_MODEL_PATH = BASE_DIR / "models" / "plate_color_svm.joblib"
