"""Shared constants for the lip-reading backend.

Values here (paths, frame count, crop size, padding, silence threshold) are
copied verbatim from the existing working script at ../../live_resnet.py so
the checkpoint and preprocessing stay in lockstep with the trained model.
"""

import os

# Project root is the parent of webui/
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CKPT_PATH = os.path.join(_PROJECT_ROOT, "grid_4speaker_best.pth")
LANDMARKER_TASK_PATH = os.path.join(_PROJECT_ROOT, "face_landmarker.task")
LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)

NUM_CLASSES = 10
NUM_FRAMES = 29
CROP_SIZE = 88
LIP_PAD = 0.4
MOVE_THRESH = 0.9  # avg pixel change below this = treated as silence
