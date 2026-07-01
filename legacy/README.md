# Legacy prototype (unrelated to the GRID digit model)

This folder archives an earlier, separate experiment that predates the digit
lip-reading system documented in the top-level [README](../README.md). It is
kept for history only — none of it is used by `training/`, `scripts/`, or
`webui/`.

**What it is:** a 5-word classifier (`hello`, `food`, `water`, `yes`, `no`)
built two ways:
- `train.py` — a Random Forest over flattened raw grayscale lip crops.
- `train_landmarks.py` / `train.py` (landmark variant) and `collect_landmarks.py`
  — hand-engineered statistics (mean/std/min/max) over normalized MediaPipe
  lip-landmark coordinates, classified with a Random Forest / small
  CNN+BiLSTM+Attention (`train.py` at repo root produced
  `lipspeak_cnn_bilstm_attention.pth`).
- `collect_data.py` — webcam data collection for the raw-pixel variant.
- `live.py` / `predict.py` — live demo and offline prediction for this
  earlier system.
- `lrw_project/` — an abandoned scaffold for a separate LRW (Lip Reading in
  the Wild) sentence/word model; most files are empty stubs.

**Not included here:** the raw training clips (`data/`, `ldata/`,
`recordings/` on the original development machine, tens of megabytes) —
left out as out of scope for this repo.

**Why it's separate:** this code uses a different input representation
(raw landmark coordinates or grayscale crops, not the 88x88 BGR ResNet18
crops), a different model, and a different vocabulary (words, not digits).
It was an earlier iteration on the way to the GRID digit system, not a
component of it.
