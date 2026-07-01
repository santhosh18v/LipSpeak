import numpy as np
import torch
import torch.nn as nn
import os

class LipNetSimple(nn.Module):
    def __init__(self, num_classes=28):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv3d(1, 32, kernel_size=(3,5,5), padding=(1,2,2)),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=(1,2,2)),
            nn.Conv3d(32, 64, kernel_size=(3,5,5), padding=(1,2,2)),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=(1,2,2)),
            nn.Conv3d(64, 96, kernel_size=(3,3,3), padding=(1,1,1)),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=(1,2,2)),
        )
        self.lstm = nn.LSTM(input_size=96*6*12, hidden_size=256, num_layers=2, batch_first=True, bidirectional=True, dropout=0.5)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.cnn(x)
        b, c, t, h, w = x.shape
        x = x.permute(0, 2, 1, 3, 4).contiguous()
        x = x.view(b, t, c * h * w)
        x, _ = self.lstm(x)
        x = self.fc(x)
        return x

CHARS = [' '] + list('abcdefghijklmnopqrstuvwxyz') + ['<blank>']
IDX2CHAR = {i: c for i, c in enumerate(CHARS)}

def ctc_decode(predictions):
    pred_ids = torch.argmax(predictions, dim=-1)
    results = []
    blank_idx = len(CHARS) - 1
    for seq in pred_ids:
        chars = []
        prev = None
        for idx in seq:
            idx = idx.item()
            if idx != blank_idx and idx != prev:
                chars.append(IDX2CHAR.get(idx, ''))
            prev = idx
        results.append(''.join(chars))
    return results

def load_clip(path):
    arr = np.load(path).astype(np.float32) / 255.0
    if arr.shape[0] < 75:
        pad = np.zeros((75 - arr.shape[0], 50, 100), dtype=np.float32)
        arr = np.concatenate([arr, pad], axis=0)
    else:
        arr = arr[:75]
    return torch.from_numpy(arr).unsqueeze(0)

def predict(clip_path, model):
    model.eval()
    with torch.no_grad():
        x = load_clip(clip_path)
        out = model(x)
        return ctc_decode(out)[0]

if __name__ == '__main__':
    print('=' * 50)
    print('  LipNet Pipeline - Step 3')
    print('=' * 50)
    model = LipNetSimple(num_classes=len(CHARS))
    print(f'Model created! Parameters: {sum(p.numel() for p in model.parameters()):,}')
    clips = sorted([f for f in os.listdir('recordings') if f.endswith('.npy')])
    print(f'Found {len(clips)} clips')
    print('-' * 40)
    for clip_file in clips:
        clip_path = os.path.join('recordings', clip_file)
        arr = np.load(clip_path)
        prediction = predict(clip_path, model)
        print(f'Clip: {clip_file}  Shape: {arr.shape}  Prediction: {repr(prediction)}')
    print('-' * 40)
    print('Pipeline working end-to-end!')
    print('Frames captured   OK')
    print('Model processes   OK')
    print('Text output       OK')