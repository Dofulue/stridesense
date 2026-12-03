"""Conditional VAE: learns knee-gait windows per class, then generates new ones.
Needs torch. Class labels: 0 normal, 1 stiff knee, 2 irregular gait."""
import torch, torch.nn as nn, torch.nn.functional as F
from gait_synth import WIN

N_IN, N_CLS, Z = WIN * 3, 3, 16


class CVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(N_IN + N_CLS, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU())
        self.mu, self.lv = nn.Linear(128, Z), nn.Linear(128, Z)
        self.dec = nn.Sequential(nn.Linear(Z + N_CLS, 128), nn.ReLU(), nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, N_IN))

    def forward(self, x, y):
        yo = F.one_hot(y, N_CLS).float()
        h = self.enc(torch.cat([x.flatten(1), yo], 1))
        mu, lv = self.mu(h), self.lv(h)
        z = mu + torch.randn_like(mu) * torch.exp(.5 * lv)       # reparameterization trick
        return self.dec(torch.cat([z, yo], 1)).view(-1, WIN, 3), mu, lv

    @torch.no_grad()
    def generate(self, y):
        z = torch.randn(len(y), Z, device=y.device)
        return self.dec(torch.cat([z, F.one_hot(y, N_CLS).float()], 1)).view(-1, WIN, 3)


def train_cvae(X, y, epochs=150, beta=0.5, dev="cpu"):
    """X: float tensor (n, WIN, 3); y: long tensor (n,). Returns a trained CVAE."""
    m = CVAE().to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    X, y = X.to(dev), y.to(dev)
    for ep in range(epochs):
        for i in torch.randperm(len(X)).split(64):
            rec, mu, lv = m(X[i], y[i])
            recon = F.mse_loss(rec, X[i], reduction="sum") / len(i)
            kl = -.5 * torch.sum(1 + lv - mu.pow(2) - lv.exp()) / len(i)
            opt.zero_grad(); (recon + beta * kl).backward(); opt.step()
        if (ep + 1) % 25 == 0:
            print(f"  cVAE epoch {ep + 1}: recon {recon.item():.1f}  kl {kl.item():.1f}")
    return m.eval()
