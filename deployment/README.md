# Egyptian License Plate Recognition (FastAPI + YOLO11)

A web application and REST API that reads the number of an Egyptian license plate
from a vehicle photo. It uses **two trained YOLO11 models** one after the other:

1. `models/plates_det.pt` finds the license plate in the vehicle image (1 class: `plate`).
2. The plate is cropped from the original image.
3. `models/chars_det.pt` finds every Arabic letter and Eastern Arabic digit on the
   crop (27 classes).
4. The characters are sorted by their position and joined into the final plate text.

No OCR library is used. Both models are used as they were trained (no retraining).

The backend is **FastAPI** (run with **Uvicorn**). A simple HTML/CSS/JavaScript page
is served by FastAPI and talks to the API.

## Project structure

```
project/
├── app/
│   ├── __init__.py
│   ├── main.py        # creates the FastAPI app, loads the models, serves the web page
│   ├── routes.py      # API endpoints (/api/health, /api/recognize)
│   ├── models.py      # loads the two YOLO models
│   ├── pipeline.py    # plate detection, cropping, character detection, ordering
│   ├── utils.py       # read uploaded images, draw boxes, encode images
│   ├── plate_color.py # optional plate colour step (SVM)
│   └── config.py      # file paths and settings (thresholds, upload limit)
├── static/
│   ├── index.html     # the frontend page
│   ├── style.css
│   └── script.js
├── models/
│   ├── plates_det.pt
│   ├── chars_det.pt
│   └── plate_color_svm.joblib
├── diagnose.py        # read-only diagnostic (versions, blocked files, port, signals)
├── requirements.txt
└── README.md
```

## Installation

You need Python 3.9 or newer. Open a terminal (Command Prompt or PowerShell on
Windows) **inside the project folder** and run:

```bat
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

(On Linux/macOS, activate with `source venv/bin/activate` instead.)

`ultralytics` installs PyTorch automatically, so the first installation can take a
few minutes.

## Running the application

From the project folder (the one that contains the `app` folder):

```bat
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Wait until the terminal shows `Application startup complete` (the two models are
loaded at startup). Then open:

| What | URL |
|---|---|
| Frontend (web page) | http://127.0.0.1:8000/ |
| Swagger API documentation | http://127.0.0.1:8000/docs |

Press `Ctrl + C` in the terminal to stop the server.
While developing, you can add `--reload` to restart the server automatically when
you change the code.

## Using the frontend

The whole frontend is one file, `static/index.html` (HTML, CSS and JavaScript together).

1. Open http://127.0.0.1:8000/ in your browser. The top-right light shows whether the server is online.
2. Drop a vehicle photo on the frame, or click it to choose a file. A preview appears.
3. Press **Read plate**. The frame scans while the server works, and a timer runs.
4. The **Plate** panel shows the recognized number (characters appear in the order they were read),
   the plate color when the color model is available, and the confidence of the plate and characters.
   **Copy plate** copies the text.
5. "How the plate was read" shows the vehicle (with a toggle for the detected plate box), the cropped
   plate, the character boxes, and one tile per character (amber = the model was unsure).
6. **Recent reads** logs every read (last 20) with a thumbnail. Use **View** to bring an old read
   back into the Plate panel, **Copy**, **Remove**, or **Clear history** (press twice to confirm).
   The history is stored in your browser (localStorage), not on the server.
7. **Choose another image** replaces the photo; **Remove** goes back to the empty drop zone.

## API endpoints

| Method | URL | Description |
|---|---|---|
| `GET` | `/api/health` | Checks that the server is running and both models are loaded |
| `POST` | `/api/recognize` | Upload a vehicle image and get the plate number as JSON |
| `GET` | `/` | The frontend page |
| `GET` | `/docs` | Swagger UI (try the API in the browser) |

### `POST /api/recognize`

- Body: `multipart/form-data` with one field named **`file`** (the image).
- Optional query parameter `include_images` (default `true`). Use `false` to
  receive only the data, without the base64 images.

**Example request (Windows Command Prompt or PowerShell):**

```bat
curl.exe -X POST "http://127.0.0.1:8000/api/recognize?include_images=false" -F "file=@car.jpg"
```

**Example request (Python):**

```python
import requests

with open("car.jpg", "rb") as f:
    response = requests.post("http://127.0.0.1:8000/api/recognize", files={"file": f})
print(response.json()["plate_text"])
```

**Example response** (real output, shortened; the image was a synthetic test image):

```json
{
  "status": "incomplete",
  "message": "Result may be INCOMPLETE or wrong: low confidence for: ٤.",
  "plate": {
    "box": { "x1": 291, "y1": 336, "x2": 609, "y2": 479 },
    "confidence": 0.8728
  },
  "plate_text": "ب ج ١٣٤",
  "characters": [
    {
      "position": 1,
      "character": "ب",
      "type": "letter",
      "confidence": 0.7514,
      "box": { "x1": 254, "y1": 87, "x2": 304, "y2": 125 }
    }
  ],
  "confidence": {
    "plate": 0.8728,
    "characters_average": 0.6926,
    "characters_lowest": 0.3621
  },
  "warnings": ["low confidence for: ٤"],
  "images": {
    "original_with_plate_box": "data:image/jpeg;base64,...",
    "plate_crop": "data:image/jpeg;base64,...",
    "characters": "data:image/jpeg;base64,..."
  }
}
```

(`characters` is cut to one item here; the real response lists every character.)

**Fields**

- `status`: `success`, `incomplete` (read, but some characters are uncertain or
  letters/digits are missing), `no_plate`, or `no_characters`.
- `plate_text`: the final plate text, empty if nothing was read.
- `plate.box`: coordinates in the **original** image. `characters[].box`:
  coordinates in the **cropped plate**.
- `images`: data URLs, so they can be used directly as `<img src="...">`.

**Error responses** (JSON like `{"detail": "..."}`)

| Code | Reason |
|---|---|
| 400 | The file is empty or is not a valid image |
| 413 | The file is larger than 10 MB |
| 422 | The `file` field is missing |
| 500 | Unexpected error while processing the image |

A valid image with no plate is **not** an error: it returns `200` with
`"status": "no_plate"`.

## How the pipeline works

```
Vehicle image -> plates_det.pt -> plate box -> crop (from the original image)
              -> chars_det.pt -> characters -> order by position -> plate text
```

Ordering rules (in `order_characters` in `app/pipeline.py`): Arabic letters are read
right to left, digits are read left to right, and the group that is further to the
right on the plate is read first. This layout rule was written from how Arabic text
works and has not been checked against a large set of real plates, so check the
results on your own images. If a plate has a different layout, this is the only
function to change.

## Plate color (optional SVM step)

`models/plate_color_svm.joblib` is a scikit-learn SVM that classifies the plate colour
(`beige, gray, light_blue, orange, red, yellow`). After the plate is cropped,
`app/plate_color.py` predicts its colour and the API adds
`"plate_color": {"label": "light_blue", "confidence": 0.93}` to the response
(`null` when unavailable). The frontend shows it under the plate number.

The step is fail-safe: if the model file is missing, unreadable, or the colour cannot be
computed, `plate_color` is `null` and plate recognition works as normal.
`GET /api/health` shows `color_model.loaded` and `color_model.ready`.

**Important:** the SVM does not take an image. It takes 8 numbers (`rule_dist_*`, the distance of
the plate colour to 8 reference colours). The `.joblib` file does not contain the code that
computes them, so `extract_color_features()` in `app/plate_color.py` must be filled in with the
original training code. Until then the model loads but colour is disabled (`ready: false`).

## Troubleshooting

First step for any of the problems below: `python diagnose.py` (changes nothing; add `--quick`
to skip the 15-second stop-signal watch). It prints the versions in use, whether port 8000 is
free, every blocked or unloadable scikit-learn/NumPy/SciPy file with its exact path, whether the
SVM loads, and whether the terminal sends stop signals by itself.
`GET /api/health` also shows why colour is unavailable (`color_model.problem`).

**Uvicorn prints `Shutting down` / `Finished server process` right after startup.**
Uvicorn only prints this after it receives a stop request (Ctrl+C, Ctrl+Break, a terminal that
closes) or after `--reload` restarts it (that case also prints `StatReload detected changes`).
It is not caused by the application code. Run the server from plain Command Prompt (not from an
IDE run button or script runner) and without `--reload`. A busy port is a different problem:
it prints an `error while attempting to bind` line.

**`DLL load failed while importing _weight_vector ... Application Control policy has blocked this file`.**
This is not a version problem. Windows (Smart App Control, WDAC or AppLocker) refuses to load an
unsigned compiled file of scikit-learn. `_weight_vector` is only the first file that is
refused; the SVM import chain is `sklearn.svm` -> `sklearn.linear_model` -> `_sgd_fast` ->
`_weight_vector`, and other compiled files may be blocked too (`diagnose.py` lists all of them).
The policy that blocked a file is normally recorded in Event Viewer under
*Applications and Services Logs > Microsoft > Windows > CodeIntegrity > Operational*
(or *AppLocker > EXE and DLL*), with the exact file name. On a university or company PC the policy
belongs to IT: ask them to allow your Python environment folder. On your own PC, check
*Windows Security > App & browser control > Smart App Control* (note: once turned off, it cannot
be turned on again without reinstalling Windows). The server keeps working without colour while
the file is blocked; the console warning and `/api/health` name the exact module.

**`InconsistentVersionWarning ... from version 1.9.0 when using version 1.9.1`.**
The SVM was saved with scikit-learn 1.9.0. Use exactly that version:
`pip install scikit-learn==1.9.0` (it is pinned in `requirements.txt`). Predictions were checked to
be identical between 1.9.0 and 1.9.1, so the warning was harmless, but the pin removes it.

## Notes

- Only one plate is read per image (the most confident one).
- If a character is missed completely, the app cannot know it is missing. It can
  only warn about low-confidence characters or a missing group of letters/digits.
- Do not print Arabic text with `print()` in the Windows console if you add code:
  the default console encoding may fail. The app itself never does this.
