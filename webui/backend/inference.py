"""Frame list -> prediction pipeline.

Combines lip detection/cropping, resampling to a fixed 29 frames, ImageNet
normalization, and the model forward pass. Also implements the "silence
gate": if the average inter-frame pixel change is below MOVE_THRESH, we
report no speech was detected rather than force a guess.
"""

from dataclasses import dataclass

import numpy as np
import torch

from .config import MOVE_THRESH, NUM_FRAMES
from .lip_detector import crop_lips_bgr, get_lip_box, make_landmarker
from .model import DEVICE, LipReader

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)


@dataclass
class DigitScore:
    digit: int
    confidence: float


@dataclass
class PredictionResult:
    silence: bool
    top3: list[DigitScore]
    movement: float
    num_crops: int


def resample(crops: list[np.ndarray], target: int = NUM_FRAMES) -> list[np.ndarray]:
    if len(crops) == target:
        return crops
    idx = np.linspace(0, len(crops) - 1, target).astype(int)
    return [crops[i] for i in idx]


def lip_movement(crops: list[np.ndarray]) -> float:
    """Average pixel change between consecutive crops. High = talking, low = still."""
    diffs = []
    for i in range(1, len(crops)):
        a = crops[i].astype(np.float32)
        b = crops[i - 1].astype(np.float32)
        diffs.append(np.abs(a - b).mean())
    return float(np.mean(diffs)) if diffs else 0.0


def extract_lip_crops(frames_bgr: list[np.ndarray], landmarker) -> list[np.ndarray]:
    """Run lip detection + crop on each raw frame, skipping frames with no detected face."""
    crops = []
    for frame in frames_bgr:
        box = get_lip_box(frame, landmarker)
        if box is None:
            continue
        crop = crop_lips_bgr(frame, box)
        if crop is not None:
            crops.append(crop)
    return crops


def predict_digit(model: LipReader, crops: list[np.ndarray]) -> PredictionResult:
    movement = lip_movement(crops)
    if movement < MOVE_THRESH:
        return PredictionResult(silence=True, top3=[], movement=movement, num_crops=len(crops))

    arr = np.stack(resample(crops), axis=0)
    x = torch.from_numpy(arr).float() / 255.0
    x = x.permute(0, 3, 1, 2).unsqueeze(0)
    x = (x - MEAN) / STD
    x = x.to(DEVICE)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0]

    top_conf, top_idx = probs.topk(min(3, probs.shape[0]))
    top3 = [
        DigitScore(digit=int(i), confidence=float(c))
        for c, i in zip(top_conf.tolist(), top_idx.tolist())
    ]
    return PredictionResult(silence=False, top3=top3, movement=movement, num_crops=len(crops))
