"""Sanity check (no deep learning): can simple features separate the synthetic classes?"""
import numpy as np
from scipy.signal import find_peaks
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from gait_synth import make_dataset, CLASSES, FS


def feats(w):
    k = w[:, 0] * 60
    pk, _ = find_peaks(k, prominence=12, distance=int(.6 * FS))
    ph = k[pk] if len(pk) else np.array([0.])
    iv = np.diff(pk) / FS if len(pk) > 2 else np.array([1., 1.])
    return [ph.mean(), ph.std(), k.max() - k.min(), iv.mean(), iv.std() / iv.mean(), len(pk)]


Xtr, ytr = make_dataset(3000, seed=1)
Xte, yte = make_dataset(1000, seed=2)
rf = RandomForestClassifier(200, random_state=0).fit([feats(w) for w in Xtr], ytr)
pred = rf.predict([feats(w) for w in Xte])
print("accuracy:", (pred == yte).mean())
print(CLASSES)
print(confusion_matrix(yte, pred))
