"""Train a GRU on synthetic knee-gait windows. Run in Google Colab or anywhere PyTorch is installed:
    python train_gru.py
Saves gait_gru.pt. Needs: torch, numpy (gait_synth.py in the same folder)."""
import numpy as np, torch, torch.nn as nn
from gait_synth import make_dataset, CLASSES

torch.manual_seed(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"


class GaitGRU(nn.Module):
    def __init__(self, n_in=3, hidden=64, n_cls=3):
        super().__init__()
        self.gru = nn.GRU(n_in, hidden, num_layers=2, batch_first=True, dropout=.2, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(.3), nn.Linear(2 * hidden, n_cls))

    def forward(self, x):                      # x: (batch, time, channels)
        out, _ = self.gru(x)
        return self.head(out.mean(dim=1))      # average over time, then classify


if __name__ == "__main__":
    Xtr, ytr = make_dataset(6000, seed=1)
    Xva, yva = make_dataset(1500, seed=2)      # separate seed = unseen windows
    Xtr, ytr = torch.tensor(Xtr).to(dev), torch.tensor(ytr).to(dev)
    Xva, yva = torch.tensor(Xva).to(dev), torch.tensor(yva).to(dev)
    model = GaitGRU().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)     # deck default: Adam, lr 1e-3
    lossf = nn.CrossEntropyLoss()
    best = 0
    for ep in range(25):
        model.train()
        for i in torch.randperm(len(Xtr)).split(64):
            opt.zero_grad()
            lossf(model(Xtr[i]), ytr[i]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            acc = (model(Xva).argmax(1) == yva).float().mean().item()
        print(f"epoch {ep + 1:2d}  validation accuracy {acc:.3f}")
        if acc > best:                          # early stopping style: keep the best on validation
            best = acc
            torch.save(model.state_dict(), "gait_gru.pt")
    print("best validation accuracy:", round(best, 3), "| classes:", CLASSES)
