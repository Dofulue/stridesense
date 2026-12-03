"""Synthetic knee-gait windows that mimic knee_signals.csv from analyze_knee_pair.m.

Classes: 0 = normal, 1 = stiff knee, 2 = irregular gait.
Channels per window (50 Hz): knee flexion (deg), knee velocity (deg/s), thigh angle (deg, mean removed).
Every class gets random sensor noise, offset and gyro drift, so the model cannot learn "drift = disease".
"""
import numpy as np

FS = 50
WIN = 6 * FS            # 6 s windows
CLASSES = ["normal", "stiff knee", "irregular gait"]


def _g(p, c, w):
    d = p - c
    d -= np.round(d)
    return np.exp(-d * d / (2 * w * w))


def _knee(p, peak):
    return 3 + 12 * _g(p, .13, .05) + (peak - 3) * _g(p, .72, .085)


def make_window(label, rng):
    if label == 0:                                   # normal
        peak, stride, var, pj = rng.uniform(52, 68), rng.uniform(.95, 1.3), rng.uniform(.005, .04), .03
    elif label == 1:                                 # stiff knee: low swing flexion
        peak, stride, var, pj = rng.uniform(20, 45), rng.uniform(1.0, 1.5), rng.uniform(.005, .05), .04
    else:                                            # irregular: variable timing and amplitude
        peak, stride, var, pj = rng.uniform(45, 68), rng.uniform(.95, 1.4), rng.uniform(.08, .18), rng.uniform(.10, .25)
    n_need = WIN + 3 * FS
    knee, thigh = [], []
    while len(knee) < n_need:
        s = max(.6, stride * (1 + var * rng.standard_normal()))
        pk = peak * (1 + pj * rng.standard_normal())
        n = int(round(s * FS))
        p = np.arange(n) / n
        knee.append(_knee(p, pk))
        thigh.append(10 + 20 * np.cos(2 * np.pi * p))
    knee = np.concatenate(knee)[:n_need]
    thigh = np.concatenate(thigh)[:n_need]
    t = np.arange(n_need) / FS
    noise = rng.uniform(.3, 3)
    knee = knee + noise * rng.standard_normal(n_need) + rng.uniform(-4, 4)
    thigh = thigh + noise * .5 * rng.standard_normal(n_need) + rng.uniform(0, 2) * t * rng.choice([0, 1], p=[.5, .5])
    k0 = rng.integers(0, 3 * FS)
    knee, thigh = knee[k0:k0 + WIN], thigh[k0:k0 + WIN]
    vel = np.gradient(knee, 1 / FS)
    vel = np.convolve(vel, np.ones(5) / 5, mode="same")
    thigh = thigh - thigh.mean()
    return np.stack([knee / 60, vel / 300, thigh / 30], axis=1).astype(np.float32)


def make_dataset(n, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, n)
    X = np.stack([make_window(int(c), rng) for c in y])
    return X, y.astype(np.int64)
