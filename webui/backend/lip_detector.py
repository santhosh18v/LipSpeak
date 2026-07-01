"""Lip landmark detection and cropping.

Ported verbatim from ../../live_resnet.py: same 40 MediaPipe FaceLandmarker
lip landmark indices, same 0.4 bounding-box padding, same 88x88 BGR crop.
Keeping this identical to the live script matters because the trained model
was fit on crops produced by this exact pipeline.
"""

import os
import subprocess
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np

from .config import CROP_SIZE, LANDMARKER_MODEL_URL, LANDMARKER_TASK_PATH, LIP_PAD

LIP_IDS = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
    78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191,
]

Box = tuple[int, int, int, int]


def ensure_landmarker_file() -> None:
    if not os.path.exists(LANDMARKER_TASK_PATH):
        subprocess.run(["curl", "-sL", LANDMARKER_MODEL_URL, "-o", LANDMARKER_TASK_PATH], check=True)


def make_landmarker() -> mp.tasks.vision.FaceLandmarker:
    ensure_landmarker_file()
    base_options = mp.tasks.BaseOptions(model_asset_path=LANDMARKER_TASK_PATH)
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_faces=1,
    )
    return mp.tasks.vision.FaceLandmarker.create_from_options(options)


def get_lip_box(bgr_frame: np.ndarray, landmarker: mp.tasks.vision.FaceLandmarker) -> Optional[Box]:
    h, w = bgr_frame.shape[:2]
    rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect(mp_image)
    if not result.face_landmarks:
        return None
    landmarks = result.face_landmarks[0]
    xs = [landmarks[i].x * w for i in LIP_IDS]
    ys = [landmarks[i].y * h for i in LIP_IDS]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    bw, bh = x1 - x0, y1 - y0
    x0 = max(0, int(x0 - bw * LIP_PAD))
    x1 = min(w, int(x1 + bw * LIP_PAD))
    y0 = max(0, int(y0 - bh * LIP_PAD))
    y1 = min(h, int(y1 + bh * LIP_PAD))
    return (x0, y0, x1, y1)


def crop_lips_bgr(bgr_frame: np.ndarray, box: Box) -> Optional[np.ndarray]:
    x0, y0, x1, y1 = box
    crop = bgr_frame[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    return cv2.resize(crop, (CROP_SIZE, CROP_SIZE))
