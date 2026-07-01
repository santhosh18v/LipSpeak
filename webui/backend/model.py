"""Model architecture and checkpoint loading.

Ported verbatim from ../../live_resnet.py so `grid_4speaker_best.pth` loads
with matching layer names (visual_encoder.resnet, visual_encoder.proj,
temporal_encoder.bilstm, temporal_encoder.norm, attention.attention,
classifier). Do not change these class definitions without a matching
retrain — the checkpoint's state_dict keys must line up exactly.
"""

import os

import torch
import torch.nn as nn
import torchvision

from .config import CKPT_PATH, NUM_CLASSES

if torch.backends.mps.is_available():
    DEVICE = "mps"
elif torch.cuda.is_available():
    DEVICE = "cuda"
else:
    DEVICE = "cpu"


class VisualEncoder(nn.Module):
    def __init__(self, hidden: int = 512) -> None:
        super().__init__()
        self.resnet = torchvision.models.resnet18(weights=None)
        self.resnet.fc = nn.Identity()
        self.proj = nn.Sequential(nn.Linear(512, hidden), nn.LayerNorm(hidden))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = x.shape
        x = x.reshape(b * t, c, h, w)
        feats = self.proj(self.resnet(x))
        return feats.reshape(b, t, -1)


class TemporalEncoder(nn.Module):
    def __init__(self, hidden: int = 512, lstm_hidden: int = 256, layers: int = 2) -> None:
        super().__init__()
        self.bilstm = nn.LSTM(
            hidden, lstm_hidden, num_layers=layers, batch_first=True, bidirectional=True
        )
        self.norm = nn.LayerNorm(lstm_hidden * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.bilstm(x)
        return self.norm(out)


class AttentionLayer(nn.Module):
    def __init__(self, dim: int = 512) -> None:
        super().__init__()
        self.attention = nn.Sequential(nn.Linear(dim, 256), nn.Tanh(), nn.Linear(256, 1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        weights = torch.softmax(self.attention(x), dim=1)
        context = (weights * x).sum(dim=1)
        return context, weights


class LipReader(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.visual_encoder = VisualEncoder(512)
        self.temporal_encoder = TemporalEncoder(512)
        self.attention = AttentionLayer(512)
        self.classifier = nn.Sequential(
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.5), nn.Linear(256, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.visual_encoder(x)
        x = self.temporal_encoder(x)
        context, _ = self.attention(x)
        return self.classifier(context)


def load_model(ckpt_path: str = CKPT_PATH, device: str = DEVICE) -> LipReader:
    """Load the trained LipReader with strict state_dict matching."""
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}")
    model = LipReader(NUM_CLASSES).to(device)
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model
