import numpy as np, os, joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

WORDS = ['hello', 'food', 'water', 'yes', 'no']
DATA_DIR = 'data'
print("="*50)
print("  LipSpeak - Training Word Classifier")
print("="*50)
X, y = [], []
for word in WORDS:
    word_dir = os.path.join(DATA_DIR, word)
    if not os.path.exists(word_dir): continue
    clips = [f for f in os.listdir(word_dir) if f.endswith('.npy')]
    print(f"  {word}: {len(clips)} clips")
    for clip_file in clips:
        arr = np.load(os.path.join(word_dir, clip_file)).astype(np.float32) / 255.0
        if arr.shape[0] < 30:
            pad = np.zeros((30 - arr.shape[0], 50, 100), dtype=np.float32)
            arr = np.concatenate([arr, pad], axis=0)
        else:
            arr = arr[:30]
        X.append(arr.flatten())
        y.append(word)
X = np.array(X)
y = np.array(y)
print(f"\nTotal samples: {len(X)}, Feature size: {X.shape[1]}")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"Train: {len(X_train)}  Test: {len(X_test)}")
print("\nTraining...")
model = RandomForestClassifier(n_estimators=200, max_depth=20, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\nAccuracy: {acc*100:.1f}%")
print(classification_report(y_test, y_pred))
joblib.dump(model, 'lipspeak_model.pkl')
print("Model saved to lipspeak_model.pkl")
print("Ready for real-time prediction!")
