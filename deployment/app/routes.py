"""API endpoints."""

import logging
import threading

from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from app import plate_color
from app.config import MAX_UPLOAD_BYTES
from app.pipeline import run_pipeline
from app.utils import decode_image, image_to_base64

router = APIRouter()
logger = logging.getLogger("plate_api")

# The YOLO models are shared by all requests. The lock makes sure only one
# request uses them at a time, so two users cannot disturb each other.
inference_lock = threading.Lock()


@router.get("/health", summary="Check that the server and both models are ready")
def health(request: Request):
    plate_model = request.app.state.plate_model
    chars_model = request.app.state.chars_model
    color_model = getattr(request.app.state, "color_model", None)
    return {
        "status": "ok",
        "plate_model": {"file": "plates_det.pt", "classes": len(plate_model.names)},
        "chars_model": {"file": "chars_det.pt", "classes": len(chars_model.names)},
        "color_model": {"loaded": color_model is not None,
                        "ready": bool(color_model and color_model["ready"]),
                        "problem": plate_color.LOAD_PROBLEM},
    }


@router.post(
    "/recognize",
    summary="Upload a vehicle image and get the license plate number",
    responses={
        400: {"description": "Empty file, or the file is not a valid image"},
        413: {"description": "File is larger than 10 MB"},
        500: {"description": "Unexpected error while processing the image"},
    },
)
def recognize(
    request: Request,
    file: UploadFile = File(..., description="Vehicle image (JPG, PNG, ...)"),
    include_images: bool = True,
):
    """
    Runs the full pipeline: plate detection -> crop -> character detection ->
    ordering -> final plate text.

    - **status**: `success`, `incomplete`, `no_plate` or `no_characters`
    - **plate_text**: the final Egyptian plate number (empty if nothing was read)
    - **include_images**: set to `false` to get only the JSON data without the
      base64 images (smaller and faster to send)
    """
    # --- Read the uploaded file and check it ---
    file_bytes = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(file_bytes) == 0:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(file_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="The file is too large (maximum 10 MB).")

    image_bgr = decode_image(file_bytes)
    if image_bgr is None:
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid image.")

    # --- Run the recognition pipeline ---
    try:
        with inference_lock:
            result, images = run_pipeline(
                image_bgr, request.app.state.plate_model, request.app.state.chars_model,
                getattr(request.app.state, "color_model", None),
            )

        if include_images:
            result["images"] = {name: image_to_base64(img) for name, img in images.items()}
    except Exception:
        logger.exception("Error while processing the image")
        raise HTTPException(status_code=500, detail="Something went wrong while processing the image.")

    return result
