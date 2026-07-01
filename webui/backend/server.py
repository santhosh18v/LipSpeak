"""FastAPI app: serves the frontend and exposes two endpoints.

- POST /api/lip_box  : single frame -> mouth bounding box (for the live overlay)
- POST /api/predict  : list of frames captured over ~2s -> silence gate + top-3 digits

The model and MediaPipe landmarker are loaded once at startup and reused
across requests. A lock guards the landmarker since MediaPipe's `detect`
is not guaranteed thread-safe when called concurrently on one instance.
"""

import base64
import os
import threading

import cv2
import numpy as np
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .inference import extract_lip_crops, predict_digit
from .lip_detector import get_lip_box, make_landmarker
from .model import load_model

MIN_CROPS = 5  # fewer detected-lip frames than this -> treat as "no face"

app = FastAPI(title="LipSpeak")

model = load_model()
landmarker = make_landmarker()
_landmarker_lock = threading.Lock()


class LipBoxRequest(BaseModel):
    image: str  # base64-encoded JPEG/PNG, optionally a data: URL


class LipBoxResponse(BaseModel):
    box: list[int] | None


class PredictRequest(BaseModel):
    frames: list[str]  # base64-encoded JPEG/PNG frames, in capture order


class DigitScoreResponse(BaseModel):
    digit: int
    confidence: float


class PredictResponse(BaseModel):
    status: str  # "ok" | "silence" | "no_face"
    top3: list[DigitScoreResponse] = []
    movement: float = 0.0
    num_crops: int = 0


def decode_base64_image(data: str) -> np.ndarray:
    if "," in data[:50]:  # strip a "data:image/jpeg;base64," prefix if present
        data = data.split(",", 1)[1]
    raw = base64.b64decode(data)
    arr = np.frombuffer(raw, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)  # BGR
    return frame


@app.post("/api/lip_box", response_model=LipBoxResponse)
def api_lip_box(req: LipBoxRequest) -> LipBoxResponse:
    frame = decode_base64_image(req.image)
    if frame is None:
        return LipBoxResponse(box=None)
    with _landmarker_lock:
        box = get_lip_box(frame, landmarker)
    return LipBoxResponse(box=list(box) if box else None)


@app.post("/api/predict", response_model=PredictResponse)
def api_predict(req: PredictRequest) -> PredictResponse:
    frames = [decode_base64_image(f) for f in req.frames]
    frames = [f for f in frames if f is not None]
    with _landmarker_lock:
        crops = extract_lip_crops(frames, landmarker)
    if len(crops) < MIN_CROPS:
        return PredictResponse(status="no_face", num_crops=len(crops))

    result = predict_digit(model, crops)
    if result.silence:
        return PredictResponse(
            status="silence", movement=result.movement, num_crops=result.num_crops
        )
    return PredictResponse(
        status="ok",
        top3=[DigitScoreResponse(digit=s.digit, confidence=s.confidence) for s in result.top3],
        movement=result.movement,
        num_crops=result.num_crops,
    )


_frontend_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "frontend")
app.mount("/", StaticFiles(directory=_frontend_dir, html=True), name="frontend")
