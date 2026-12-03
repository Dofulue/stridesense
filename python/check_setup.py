"""Run this first:  python check_setup.py
Confirms the packages import and that the GRU and cVAE accept a batch of windows."""
import sys
print("Python", sys.version.split()[0])
try:
    import numpy, pandas, scipy, sklearn, torch
except ImportError as e:
    sys.exit(f"Missing package: {e.name}. Run:  python -m pip install -r requirements.txt")
print("torch", torch.__version__, "| GPU available:", torch.cuda.is_available())

from gait_synth import make_dataset, WIN
from train_gru import GaitGRU
from cvae import CVAE

X, y = make_dataset(8, seed=0)
X, y = torch.tensor(X), torch.tensor(y)
print("window batch:", tuple(X.shape), "(expected (8, %d, 3))" % WIN)
print("GRU output:  ", tuple(GaitGRU()(X).shape), "(expected (8, 3))")
rec, mu, lv = CVAE()(X, y)
print("cVAE output: ", tuple(rec.shape), "(expected (8, %d, 3))" % WIN)
print("cVAE sample: ", tuple(CVAE().generate(y).shape))
print("\nAll good. Next: python train_gru.py")
