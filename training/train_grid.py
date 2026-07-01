"""
train_grid.py — Train the LipSpeak digit lip-reading model on the GRID corpus.

Model:   ResNet18 (visual) -> BiLSTM (temporal) -> Attention -> classifier
Task:    Recognize spoken digits 0-9 from silent lip video.
Input:   Cached lip-crop clips, shape (29, 88, 88, 3), uint8, BGR.

This script supports two evaluation modes, controlled by SPLIT_MODE:
  - "pooled":          random 80/10/10 split (speakers appear in both train and test).
                       Reports optimistic accuracy (~95%).
  - "speaker_disjoint": hold out one speaker entirely for testing.
                       Reports honest speaker-independent accuracy (much lower).

The gap between these two numbers is the key finding of the project:
the model largely memorizes speaker identity rather than learning
speaker-independent lip-reading.

Usage:
    python train_grid.py
Adjust the CONFIG block below (cache dir, split mode, held-out speaker, epochs).
"""

from __future__ import annotations

import os
import glob
import random
import collections

import numpy as np
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import Dataset, DataLoader


# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------
CACHE_DIR: str = "lip_cache"          # folder of .npy lip-crop clips
NUM_CLASSES: int = 10                  # digits 0-9
NUM_FRAMES: int = 29
IMG_SIZE: int = 88
BATCH_SIZE: int = 16
EPOCHS: int = 30
LR: float = 1e-4
WEIGHT_DECAY: float = 1e-4

SPLIT_MODE: str = "pooled"             # "pooled" or "speaker_disjoint"
HELD_OUT_SPEAKER: str = "s9"           # used only when SPLIT_MODE == "speaker_disjoint"

CKPT_PATH: str = "grid_best.pth"
SEED: int = 42

DEVICE: str = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ----------------------------------------------------------------------
# MODEL
# ----------------------------------------------------------------------
class VisualEncoder(nn.Module):
    """Per-frame appearance features: ResNet18 backbone -> projected embedding."""

    def __init__(self, hidden: int = 512) -> None:
        super().__init__()
        self.resnet = torchvision.models.resnet18(weights="IMAGENET1K_V1")
        self.resnet.fc = nn.Identity()                       # keep 512-dim features
        self.proj = nn.Sequential(nn.Linear(512, hidden), nn.LayerNorm(hidden))

    def forward(self, x: torch.Tensor) -> torch.Tensor:      # x: (B, T, 3, H, W)
        b, t, c, h, w = x.shape
        x = x.reshape(b * t, c, h, w)
        feats = self.proj(self.resnet(x))                    # (B*T, hidden)
        return feats.reshape(b, t, -1)                       # (B, T, hidden)


class TemporalEncoder(nn.Module):
    """Model how the mouth changes over time with a bidirectional LSTM."""

    def __init__(self, hidden: int = 512, lstm_hidden: int = 256, layers: int = 2) -> None:
        super().__init__()
        self.bilstm = nn.LSTM(
            hidden, lstm_hidden, num_layers=layers,
            batch_first=True, bidirectional=True,
        )
        self.norm = nn.LayerNorm(lstm_hidden * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:      # (B, T, hidden)
        out, _ = self.bilstm(x)
        return self.norm(out)                                # (B, T, 512)


class AttentionLayer(nn.Module):
    """Weighted pooling over frames: focus on the most informative moments."""

    def __init__(self, dim: int = 512) -> None:
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(dim, 256), nn.Tanh(), nn.Linear(256, 1)
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        weights = torch.softmax(self.attention(x), dim=1)    # (B, T, 1)
        context = (weights * x).sum(dim=1)                   # (B, 512)
        return context, weights


class LipReader(nn.Module):
    """Full model: visual -> temporal -> attention -> digit classifier."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.visual_encoder = VisualEncoder(512)
        self.temporal_encoder = TemporalEncoder(512)
        self.attention = AttentionLayer(512)
        self.classifier = nn.Sequential(
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.visual_encoder(x)
        x = self.temporal_encoder(x)
        context, _ = self.attention(x)
        return self.classifier(context)


# ----------------------------------------------------------------------
# LABELS & SPEAKER PARSING
# ----------------------------------------------------------------------
def _stem(path: str) -> str:
    """Filename without extension, with any 'sN_' speaker prefix removed."""
    name = os.path.basename(path).replace(".npy", "")
    return name.split("_", 1)[1] if "_" in name else name


def label_from_filename(path: str) -> int | None:
    """
    GRID encodes the spoken word at position 4 of the stem.
    Digits 1-9 appear literally; 'zero' is encoded as the letter 'z'.
    Returns 0-9, or None if this clip is not a digit word.
    """
    ch = _stem(path)[4]
    if ch.isdigit():
        return int(ch)
    if ch == "z":            # GRID writes "zero" as 'z'
        return 0
    return None


def speaker_of(path: str) -> str:
    """Speaker id from the filename prefix ('s5', 's6', ...), or 'other'."""
    name = os.path.basename(path).replace(".npy", "")
    return name.split("_", 1)[0] if "_" in name else "other"


# ----------------------------------------------------------------------
# DATASET
# ----------------------------------------------------------------------
class LipDataset(Dataset):
    """Loads cached (29, 88, 88, 3) uint8 clips, normalizes, optional flip augment."""

    _MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    _STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def __init__(self, files: list[str], augment: bool = False) -> None:
        self.files = files
        self.augment = augment

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        arr = np.load(self.files[i])                         # (29, 88, 88, 3)
        x = torch.from_numpy(arr).float() / 255.0
        x = x.permute(0, 3, 1, 2)                            # (29, 3, 88, 88)
        x = (x - self._MEAN) / self._STD
        if self.augment and random.random() < 0.5:
            x = torch.flip(x, dims=[3])                      # horizontal flip
        return x, label_from_filename(self.files[i])


# ----------------------------------------------------------------------
# DATA SPLITTING
# ----------------------------------------------------------------------
def build_splits(cache_dir: str) -> tuple[list[str], list[str], list[str]]:
    files = sorted(glob.glob(os.path.join(cache_dir, "*.npy")))
    files = [f for f in files if label_from_filename(f) is not None]
    if not files:
        raise RuntimeError(f"No digit clips found in {cache_dir}")

    print(f"Total clips: {len(files)}")
    print("By speaker:", dict(collections.Counter(speaker_of(f) for f in files)))

    if SPLIT_MODE == "speaker_disjoint":
        # Hold out one speaker entirely — the honest generalization test.
        train = [f for f in files if speaker_of(f) != HELD_OUT_SPEAKER]
        test = [f for f in files if speaker_of(f) == HELD_OUT_SPEAKER]
        random.shuffle(train)
        n_val = int(0.1 * len(train))
        val, train = train[:n_val], train[n_val:]
    else:
        # Pooled random split — speakers appear in both train and test.
        random.shuffle(files)
        n = len(files)
        n_tr, n_val = int(0.8 * n), int(0.1 * n)
        train, val, test = files[:n_tr], files[n_tr:n_tr + n_val], files[n_tr + n_val:]

    print(f"Split={SPLIT_MODE}  train={len(train)} val={len(val)} test={len(test)}")
    return train, val, test


# ----------------------------------------------------------------------
# TRAIN / EVAL
# ----------------------------------------------------------------------
def run_epoch(model, loader, criterion, optimizer=None) -> tuple[float, float]:
    train = optimizer is not None
    model.train() if train else model.eval()
    total = correct = 0
    loss_sum = 0.0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits = model(x)
            loss = criterion(logits, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * y.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += y.size(0)
    return loss_sum / total, correct / total


def main() -> None:
    print(f"Device: {DEVICE}")
    train_files, val_files, test_files = build_splits(CACHE_DIR)

    train_loader = DataLoader(LipDataset(train_files, augment=True),
                              batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=2, drop_last=True)
    val_loader = DataLoader(LipDataset(val_files), batch_size=BATCH_SIZE, num_workers=2)
    test_loader = DataLoader(LipDataset(test_files), batch_size=BATCH_SIZE, num_workers=2)

    model = LipReader(NUM_CLASSES).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss()

    best_val = 0.0
    for epoch in range(1, EPOCHS + 1):
        _, tr_acc = run_epoch(model, train_loader, criterion, optimizer)
        _, val_acc = run_epoch(model, val_loader, criterion)
        scheduler.step()
        print(f"Epoch {epoch:2d}  train {tr_acc * 100:5.1f}%  val {val_acc * 100:5.1f}%")
        if val_acc > best_val:
            best_val = val_acc
            torch.save(model.state_dict(), CKPT_PATH)

    model.load_state_dict(torch.load(CKPT_PATH, map_location=DEVICE))
    _, test_acc = run_epoch(model, test_loader, criterion)
    print("\n" + "=" * 48)
    print(f"Split mode:        {SPLIT_MODE}")
    if SPLIT_MODE == "speaker_disjoint":
        print(f"Held-out speaker:  {HELD_OUT_SPEAKER} (never seen in training)")
    print(f"Best val accuracy: {best_val * 100:.1f}%")
    print(f"Test accuracy:     {test_acc * 100:.1f}%")
    print("=" * 48)


if __name__ == "__main__":
    main()
