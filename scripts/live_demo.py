import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import time
import subprocess
import numpy as np
import cv2
import torch
import torch.nn as nn
import torchvision
import mediapipe as mp

_REPO_ROOT  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT_PATH   = os.path.join(_REPO_ROOT, "grid_4speaker_best.pth")
NUM_CLASSES = 10
NUM_FRAMES  = 29
CROP_SIZE   = 88
LIP_PAD     = 0.4
RECORD_SECS = 2.0
MOVE_THRESH = 0.9  # below this = treated as silence (calibrate from printed values)

if torch.backends.mps.is_available():
    DEVICE = "mps"
elif torch.cuda.is_available():
    DEVICE = "cuda"
else:
    DEVICE = "cpu"

class VisualEncoder(nn.Module):
    def __init__(self, hidden=512):
        super().__init__()
        self.resnet = torchvision.models.resnet18(weights=None)
        self.resnet.fc = nn.Identity()
        self.proj = nn.Sequential(nn.Linear(512, hidden), nn.LayerNorm(hidden))
    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.reshape(B * T, C, H, W)
        feats = self.proj(self.resnet(x))
        return feats.reshape(B, T, -1)

class TemporalEncoder(nn.Module):
    def __init__(self, hidden=512, lstm_hidden=256, layers=2):
        super().__init__()
        self.bilstm = nn.LSTM(hidden, lstm_hidden, num_layers=layers,
                              batch_first=True, bidirectional=True)
        self.norm = nn.LayerNorm(lstm_hidden * 2)
    def forward(self, x):
        out, _ = self.bilstm(x)
        return self.norm(out)

class AttentionLayer(nn.Module):
    def __init__(self, dim=512):
        super().__init__()
        self.attention = nn.Sequential(nn.Linear(dim, 256), nn.Tanh(), nn.Linear(256, 1))
    def forward(self, x):
        weights = torch.softmax(self.attention(x), dim=1)
        context = (weights * x).sum(dim=1)
        return context, weights

class LipReader(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.visual_encoder = VisualEncoder(512)
        self.temporal_encoder = TemporalEncoder(512)
        self.attention = AttentionLayer(512)
        self.classifier = nn.Sequential(
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )
    def forward(self, x):
        x = self.visual_encoder(x)
        x = self.temporal_encoder(x)
        context, _ = self.attention(x)
        return self.classifier(context)

LIP_IDS = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
    78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191,
]
MODEL_TASK = os.path.join(_REPO_ROOT, "face_landmarker.task")
MODEL_URL  = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
              "face_landmarker/float16/latest/face_landmarker.task")

def ensure_landmarker_file():
    if not os.path.exists(MODEL_TASK):
        print("Downloading face landmarker model...")
        subprocess.run(["curl", "-sL", MODEL_URL, "-o", MODEL_TASK], check=True)

def make_landmarker():
    ensure_landmarker_file()
    Base = mp.tasks.BaseOptions
    FL = mp.tasks.vision.FaceLandmarker
    FLO = mp.tasks.vision.FaceLandmarkerOptions
    Mode = mp.tasks.vision.RunningMode
    opts = FLO(base_options=Base(model_asset_path=MODEL_TASK),
               running_mode=Mode.IMAGE, num_faces=1)
    return FL.create_from_options(opts)

def get_lip_box(bgr_frame, landmarker):
    h, w = bgr_frame.shape[:2]
    rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    res = landmarker.detect(mp_img)
    if not res.face_landmarks:
        return None
    lm = res.face_landmarks[0]
    xs = [lm[i].x * w for i in LIP_IDS]
    ys = [lm[i].y * h for i in LIP_IDS]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    bw, bh = x1 - x0, y1 - y0
    x0 = max(0, int(x0 - bw * LIP_PAD)); x1 = min(w, int(x1 + bw * LIP_PAD))
    y0 = max(0, int(y0 - bh * LIP_PAD)); y1 = min(h, int(y1 + bh * LIP_PAD))
    return (x0, y0, x1, y1)

def crop_lips_bgr(bgr_frame, box):
    x0, y0, x1, y1 = box
    crop = bgr_frame[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    return cv2.resize(crop, (CROP_SIZE, CROP_SIZE))

def resample(seq, target=NUM_FRAMES):
    if len(seq) == target:
        return seq
    idx = np.linspace(0, len(seq) - 1, target).astype(int)
    return [seq[i] for i in idx]

def lip_movement(crops):
    """Average pixel change between frames. High = talking, low = still."""
    diffs = []
    for i in range(1, len(crops)):
        a = crops[i].astype(np.float32)
        b = crops[i-1].astype(np.float32)
        diffs.append(np.abs(a - b).mean())
    return float(np.mean(diffs)) if diffs else 0.0

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
STD  = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)

def predict(model, crops):
    arr = np.stack(resample(crops), axis=0)
    x = torch.from_numpy(arr).float() / 255.0
    x = x.permute(0, 3, 1, 2).unsqueeze(0)
    x = (x - MEAN) / STD
    x = x.to(DEVICE)
    with torch.no_grad():
        out = model(x)
        logits = out[0] if isinstance(out, tuple) else out
        probs = torch.softmax(logits, dim=1)[0]
        conf, idx = probs.max(0)
    return int(idx.item()), float(conf.item())

def speak(text):
    try:
        subprocess.Popen(["say", text])
    except Exception:
        pass

def main():
    print(f"Device: {DEVICE}")
    if not os.path.exists(CKPT_PATH):
        print(f"Checkpoint not found at {CKPT_PATH}")
        return
    model = LipReader(NUM_CLASSES).to(DEVICE)
    state = torch.load(CKPT_PATH, map_location=DEVICE)
    model.load_state_dict(state)
    model.eval()
    print("Model loaded. Opening webcam...")
    landmarker = make_landmarker()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam.")
        return
    last_text = "Press SPACE to speak a digit"
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        box = get_lip_box(frame, landmarker)
        if box:
            cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (0, 165, 255), 2)
        cv2.putText(frame, last_text, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("LipSpeak", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key == ord(' '):
            for n in ["3", "2", "1", "SPEAK NOW"]:
                ok, f = cap.read()
                f = cv2.flip(f, 1)
                cv2.putText(f, n, (250, 250), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 255), 5)
                cv2.imshow("LipSpeak", f)
                cv2.waitKey(500)
            crops, t0 = [], time.time()
            while time.time() - t0 < RECORD_SECS:
                ok, f = cap.read()
                if not ok:
                    break
                f = cv2.flip(f, 1)
                b = get_lip_box(f, landmarker)
                if b:
                    c = crop_lips_bgr(f, b)
                    if c is not None:
                        crops.append(c)
                cv2.putText(f, "RECORDING...", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                cv2.imshow("LipSpeak", f)
                cv2.waitKey(1)
            if len(crops) < 5:
                last_text = "No lips detected - try again"
                continue
            movement = lip_movement(crops)
            print(f"movement = {movement:.2f}")
            if movement < MOVE_THRESH:
                last_text = "No speech detected - try again"
                continue
            digit, conf = predict(model, crops)
            last_text = f"Digit: {digit}  ({conf*100:.0f}%)"
            print(last_text)
            speak(str(digit))
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()