# LipSpeak

A lip-reading system that recognizes spoken digits (0-9) from silent webcam
video, paired with a human-in-the-loop web UI that stays useful even where
the model doesn't generalize perfectly.

This project is as much about an **honest evaluation** as it is about the
model itself: it surfaces a common failure mode in small lip-reading
datasets — the model memorizing *who* is speaking rather than learning
*what* they said — and designs the product around that limitation instead
of hiding it.

## Motivation

Lip reading from video is a genuinely hard perception task even for humans.
Off-the-shelf demos of "AI lip reading" often report headline accuracy
numbers from a random train/test split, which — with only a handful of
speakers — can look deceptively strong because the model has simply seen
each speaker's mouth shape before. This project trains a real model on the
GRID audio-visual corpus, deliberately measures both the optimistic
(pooled) and honest (speaker-disjoint) accuracy, and builds a UI that
compensates for the gap with human confirmation instead of overselling the
model's confidence.

## Architecture

```mermaid
flowchart LR
    A["Webcam frame\n(BGR)"] --> B["MediaPipe FaceLandmarker\n40 lip landmarks, 0.4x padding"]
    B --> C["Crop + resize\n88x88 BGR, 29 frames"]
    C --> D["VisualEncoder\nResNet18 (ImageNet-init) -> Linear+LayerNorm"]
    D --> E["TemporalEncoder\n2-layer BiLSTM -> LayerNorm"]
    E --> F["AttentionLayer\nweighted pooling over 29 frames"]
    F --> G["Classifier\nLinear -> ReLU -> Dropout -> Linear"]
    G --> H["Softmax over 10 digits"]
```

- **Visual encoder**: ResNet18 backbone (`torchvision`), FC head replaced
  with identity, projected to a 512-d embedding per frame.
- **Temporal encoder**: 2-layer bidirectional LSTM over the 29-frame
  sequence, followed by LayerNorm.
- **Attention**: a small MLP scores each frame; scores are softmaxed into
  weights and used to pool the sequence into one context vector — the model
  learns which frames (e.g. the moment of mouth closure) matter most.
- **Classifier**: a 2-layer MLP head over the pooled context, producing
  logits for digits 0-9.

Input pipeline: each frame is cropped to the mouth region using 40 MediaPipe
FaceLandmarker lip landmarks with 40% bounding-box padding, resized to
88x88, kept in BGR, and normalized with ImageNet mean/std. Clips are
resampled to a fixed 29 frames.

## Results

| Evaluation | Setup | Accuracy |
|---|---|---|
| Pooled split | Random 80/10/10 split; all speakers appear in both train and test | **95%** |
| Speaker-disjoint | 2 training speakers, tested on a fully held-out speaker | **~12%** |
| Speaker-disjoint | 7 training speakers, tested on a fully held-out speaker | **20.3%** |

### The key finding

The 95% pooled number is the kind of accuracy you'd see quoted in a demo —
and it is real, but it is measuring the wrong thing. The moment the test
speaker is held out entirely, accuracy collapses to barely above chance
(10% for 10 classes) with only two training speakers, and only climbs to
~20% with seven. **The model is largely memorizing speaker-specific mouth
shape and motion patterns rather than learning speaker-independent
visemes.** Adding more speakers helps, but slowly — this is a data-scale
problem, not a one-line architecture fix. Any lip-reading demo (including
this one) that reports only a pooled number without a speaker-disjoint
figure should be read skeptically.

## Human-in-the-loop UI

Given that limitation, the web UI (`webui/`) is designed to be useful
*despite* imperfect speaker-independent accuracy, rather than pretending the
problem is solved:

- **Live lip tracking** — a bounding box overlay shows the detected mouth
  region in real time, so the user can confirm framing before recording.
- **Silence gate** — average inter-frame pixel change in the lip crop is
  measured; if it's below a calibrated threshold, the UI reports "no speech
  detected" instead of forcing a guess on a still face.
- **Top-3 + tap-to-confirm** — rather than auto-committing the top-1
  prediction, the UI shows the three most likely digits with confidence
  bars and asks the user to tap the correct one.
- **Text-to-speech only on confirmation** — the browser's `speechSynthesis`
  API speaks the digit the user actually confirmed, never a low-confidence
  guess the model made on its own.

This turns a ~20% speaker-disjoint classifier into a system that's still
practically usable: worst case, the user picks from three options instead
of typing; the model narrows the search space even when it can't be fully
trusted to decide alone.

## Repo structure

```
LipSpeak/
├── training/
│   └── train_grid.py        # trains the model on cached GRID lip-crops (pooled or speaker-disjoint mode)
├── scripts/
│   └── live_demo.py          # standalone OpenCV/webcam demo (no browser needed)
├── webui/
│   ├── app.py                 # `python app.py` starts the FastAPI server + opens the browser
│   ├── backend/                # model definition, lip detection, inference, FastAPI routes
│   └── frontend/               # webcam UI: live tracking, countdown, top-3 confirm, TTS
├── legacy/                    # an earlier, unrelated 5-word prototype (see legacy/README.md)
├── requirements.txt
└── LICENSE
```

## Getting the model and data

To keep this repository small, the trained checkpoint and the dataset are
**not** included in git (see `.gitignore`).

- **Dataset**: trained on the [GRID audio-visual corpus](https://spandh.dcs.shef.ac.uk/gridcorpus/)
  (Cooke et al.), a public dataset of sentence-level recordings from
  multiple speakers. `training/train_grid.py` expects a `lip_cache/`
  directory of pre-extracted `.npy` clips, shape `(29, 88, 88, 3)` uint8
  BGR, one per digit utterance — produced with the same MediaPipe crop
  pipeline used at inference time (see `webui/backend/lip_detector.py` /
  `scripts/live_demo.py`). A separate cache-building script is not included
  in this repo.
- **Checkpoint**: `grid_4speaker_best.pth` is not committed. Place it at the
  repo root (next to `webui/`, `training/`, `scripts/`) before running the
  web UI or the CLI demo. [Add your own hosting link here — e.g. a GitHub
  Release asset, Hugging Face Hub, or Google Drive link — once you've
  uploaded the checkpoint somewhere.]
- **Face landmarker model**: `face_landmarker.task` (MediaPipe) is
  auto-downloaded to the repo root on first run; no manual step needed.

## Running it

### Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Place `grid_4speaker_best.pth` at the repo root (see above).

### Web UI (recommended)

```bash
cd webui
python app.py
```

Opens `http://127.0.0.1:8000` in your browser. Grant camera access, then use
the live tracking box, Record button, and top-3 confirm-and-speak flow
described above.

### CLI demo

```bash
python scripts/live_demo.py
```

An OpenCV-window alternative to the web UI: press SPACE to record ~2s after
a countdown, `q` to quit. Speaks the top-1 prediction via `say` (macOS) —
this path does not have the top-3 human-in-the-loop confirmation the web UI
has, so treat it as a quick diagnostic tool rather than the primary demo.

### Training

```bash
cd training
python train_grid.py
```

Edit the `CONFIG` block at the top of `train_grid.py` to point `CACHE_DIR`
at your `lip_cache/` folder and choose `SPLIT_MODE`:

- `"pooled"` — random 80/10/10 split (reproduces the ~95% figure).
- `"speaker_disjoint"` — set `HELD_OUT_SPEAKER` to a GRID speaker id (e.g.
  `"s9"`) to hold that speaker out entirely (reproduces the ~12-20% figures,
  depending on how many other speakers are in `lip_cache/`).

## Future work

- **Pretrained self-supervised visual encoders** (e.g. AV-HuBERT, or a
  lip-reading-specific pretrained backbone) in place of an ImageNet-only
  ResNet18 — likely to close a meaningful chunk of the speaker-disjoint gap,
  since these encoders are trained to be robust to identity, lighting, and
  head pose rather than optimized purely for object classification.
- **More training speakers.** The 12% -> 20.3% jump from 2 -> 7 speakers is
  the clearest lever available in-repo; GRID has 33 speakers in total, most
  of which aren't yet in the training set.
- **Speaker-invariance techniques** — adversarial speaker classifiers,
  feature normalization per-speaker, or explicit viseme-level supervision,
  to directly penalize the model for encoding identity.
- **Confidence calibration** — the top-3 UI would benefit from a
  calibrated confidence score (e.g. temperature scaling validated on a
  speaker-disjoint set) rather than raw softmax output, which tends to be
  overconfident.
- **Expanded vocabulary** beyond digits, once speaker-disjoint accuracy on
  digits is solid enough to justify the added complexity.

## License

MIT — see [LICENSE](LICENSE).
