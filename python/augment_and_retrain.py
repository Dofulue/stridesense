"""Does generated data help? Compares a GRU trained on a SMALL real set against the same GRU
trained on that set plus cVAE-generated windows, on a larger held-out set.
    python augment_and_retrain.py
To use your own recordings, replace load_real() with windows from your labeled trials
(float32 array (n, 300, 3) and int labels; see predict_knee_csv.py for how windows are built)."""
import numpy as np, torch, torch.nn as nn
from gait_synth import make_dataset, CLASSES
from cvae import train_cvae
from train_gru import GaitGRU

torch.manual_seed(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"
N_REAL, N_GEN = 90, 3000


def load_real():
    return make_dataset(N_REAL, seed=5)       # stand-in: a small "real" set (30 per class, roughly)


def fit_gru(X, y, epochs=25):
    m = GaitGRU().to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    lossf = nn.CrossEntropyLoss()
    X, y = X.to(dev), y.to(dev)
    for _ in range(epochs):
        m.train()
        for i in torch.randperm(len(X)).split(64):
            opt.zero_grad(); lossf(m(X[i]), y[i]).backward(); opt.step()
    return m.eval()


def acc(m, X, y):
    with torch.no_grad():
        return (m(X.to(dev)).argmax(1).cpu() == y).float().mean().item()


Xr, yr = [torch.tensor(a) for a in load_real()]
Xte, yte = [torch.tensor(a) for a in make_dataset(2000, seed=99)]

print("1) GRU on the small real set only")
a0 = acc(fit_gru(Xr, yr), Xte, yte)

print("2) Training the cVAE on the small real set, then generating", N_GEN, "windows")
vae = train_cvae(Xr, yr, dev=dev)
yg = torch.arange(N_GEN) % 3
Xg = vae.generate(yg.to(dev)).cpu()
torch.save(vae.state_dict(), "gait_cvae.pt")

print("3) GRU on real + generated")
a1 = acc(fit_gru(torch.cat([Xr, Xg]), torch.cat([yr, yg])), Xte, yte)

print(f"\nHeld-out accuracy ({len(yte)} windows): real only {a0:.3f} | real + generated {a1:.3f}")
print("Classes:", CLASSES)
