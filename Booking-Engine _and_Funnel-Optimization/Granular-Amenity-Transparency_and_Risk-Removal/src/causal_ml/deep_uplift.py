"""PyTorch GPU TARNet and DragonNet for CATE estimation (binary outcome)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.gpu_backend import get_device, log_acceleration


class _Net(nn.Module):
    def __init__(self, d: int, hidden: int = 64, dragon: bool = False):
        super().__init__()
        self.dragon = dragon
        self.rep = nn.Sequential(nn.Linear(d, hidden), nn.ELU(), nn.Linear(hidden, hidden), nn.ELU())
        self.h0 = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.ELU(), nn.Linear(hidden // 2, 1))
        self.h1 = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.ELU(), nn.Linear(hidden // 2, 1))
        if dragon:
            self.prop = nn.Linear(hidden, 1)          # propensity head
            self.eps = nn.Parameter(torch.zeros(1))   # targeted-regularisation perturbation

    def forward(self, x):
        z = self.rep(x)
        out = {"y0": self.h0(z).squeeze(1), "y1": self.h1(z).squeeze(1)}
        if self.dragon:
            out["g"] = self.prop(z).squeeze(1)
        return out


class _DeepUplift:
    name = "TARNet"
    dragon = False

    def __init__(self, epochs: int = 40, lr: float = 2e-3, batch: int = 1024, alpha: float = 1.0, beta: float = 1.0,
                 seed: int = 0):
        self.epochs, self.lr, self.batch, self.alpha, self.beta, self.seed = epochs, lr, batch, alpha, beta, seed

    def fit(self, X, t, y):
        log_acceleration(self.name)
        torch.manual_seed(self.seed)
        self.dev = get_device()
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Xt = torch.as_tensor((X - self.mu) / self.sd, dtype=torch.float32, device=self.dev)
        T = torch.as_tensor(t, dtype=torch.float32, device=self.dev)
        Y = torch.as_tensor(y, dtype=torch.float32, device=self.dev)
        self.net = _Net(X.shape[1], dragon=self.dragon).to(self.dev)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        n = len(Xt)
        for _ in range(self.epochs):
            perm = torch.randperm(n, device=self.dev)
            for i in range(0, n, self.batch):
                idx = perm[i:i + self.batch]
                o = self.net(Xt[idx])
                tb, yb = T[idx], Y[idx]
                logit = torch.where(tb == 1, o["y1"], o["y0"])
                loss = F.binary_cross_entropy_with_logits(logit, yb)
                if self.dragon:
                    loss = loss + self.alpha * F.binary_cross_entropy_with_logits(o["g"], tb)
                    g = torch.sigmoid(o["g"]).clamp(0.05, 0.95)
                    q = torch.sigmoid(logit)
                    q_tilde = q + self.net.eps * (tb / g - (1 - tb) / (1 - g))   # targeted regularisation
                    loss = loss + self.beta * F.mse_loss(q_tilde, yb)
                opt.zero_grad()
                loss.backward()
                opt.step()
        return self

    @torch.no_grad()
    def predict(self, X):
        self.net.eval()
        x = torch.as_tensor((X - self.mu) / self.sd, dtype=torch.float32, device=self.dev)
        o = self.net(x)
        return (torch.sigmoid(o["y1"]) - torch.sigmoid(o["y0"])).cpu().numpy()


class TARNet(_DeepUplift):
    name = "TARNet"
    dragon = False


class DragonNet(_DeepUplift):
    name = "DragonNet"
    dragon = True
