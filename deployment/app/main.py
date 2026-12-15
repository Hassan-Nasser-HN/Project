"""
FastAPI application: serves the API (/api/...) and the web page (/).

Run from the project folder with:
    python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import STATIC_DIR
from app.models import load_models
from app.plate_color import load_color_model
from app.routes import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Runs once when the server starts: load both YOLO models into memory
    app.state.plate_model, app.state.chars_model = load_models()
    app.state.color_model = load_color_model()   # None if it cannot be loaded
    yield


app = FastAPI(
    title="Egyptian License Plate Recognition API",
    description="Upload a vehicle image. Model 1 finds the plate, "
                "Model 2 reads its characters.",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(router, prefix="/api")                       # API endpoints
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")  # CSS and JS


@app.get("/", include_in_schema=False)
def home():
    """Serve the frontend page."""
    return FileResponse(STATIC_DIR / "index.html")
