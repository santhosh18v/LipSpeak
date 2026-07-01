import numpy as np, os, joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler

WORDS = ['hello','food','water','yes','no']
DATA_DIR = 'ldata'

def extract_features(arr):
    # arr shape: (30, 80)
    frames = arr.reshape(30, 40, 2)
    features = []
    for frame in frames:
        cx = frame[:,0].mean()
        cy = frame[:,1].mean()
        f = frame.copy()
        f[:,0] -= cx
        f[:,1] -= cy
        scale = np.sqrt(((f**2).sum(axis=1)).mean())
        if scale > 0:
            f /= scale
        features.append(f.flatten())
    features = np.array(features)
    # Use mean, std, min, max across frames = richer features
    return np.concatenate([
        features.mean(axis=0),
        features.std(axis=0),
        features.max(axis=0),
        features.min(axis=0),
    ])

print("="*50)
print("  LipSpeak - Training with Rich Features")
print("="*50)

X, y = [], []
for word in WORDS:
    word_dir = os.path.join(DATA_DIR, word)
    clips = [f for f in os.listdir(word_dir) if f.endswith('.npy')]
    print(f"  {word}: {len(clips)} clips")
    for clip_file in clips:
        arr = np.load(os.path.join(word_dir, clip_file)).astype(np.float32)
        if arr.shape[0] < 30:
            pad = np.zeros((30-arr.shape[0], 80), dtype=np.float32)
            arr = np.concatenate([arr, pad], axis=0)
        feat = extract_features(arr[:30])
        X.append(feat)
        y.append(word)

X = np.array(X); y = np.array(y)
print(f"\nSamples: {len(X)}, Feature size: {X.shape[1]}")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# cross validation to check real accuracy
rf = RandomForestClassifier(n_estimators=500,random_state=42,n_jobs=-1)
cv_scores = cross_val_score(rf, X_scaled, y, cv=5)
print(f"Cross-validation accuracy: {cv_scores.mean()*100:.1f}% (+/- {cv_scores.std()*100:.1f}%)")

X_train,X_test,y_train,y_test = train_test_split(X_scaled,y,test_size=0.2,random_state=42,stratify=y)
rf.fit(X_train,y_train)
print(f"Test accuracy: {accuracy_score(y_test,rf.predict(X_test))*100:.1f}%")
print(classification_report(y_test,rf.predict(X_test)))

joblib.dump({'model':rf,'scaler':scaler},'lipspeak_model.pkl')
print("Model saved!")
