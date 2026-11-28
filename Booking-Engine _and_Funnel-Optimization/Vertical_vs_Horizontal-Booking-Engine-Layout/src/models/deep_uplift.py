"""PyTorch (GPU) TARNet and DragonNet for CATE estimation on binary outcomes."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.gpu_utils import get_device, log_mem, set_seed

log = logging.getLogger("deep")


class _Net(nn.Module):
    def __init__(self, d_in: int, hidden: int, dragon: bool, dropout: float = 0.1):
        super().__init__()
        self.dragon = dragon
        self.trunk = nn.Sequential(nn.Linear(d_in, hidden), nn.ELU(), nn.Dropout(dropout),
                                   nn.Linear(hidden, hidden), nn.ELU(), nn.Dropout(dropout),
                                   nn.Linear(hidden, hidden), nn.ELU())

        def head():
            return nn.Sequential(nn.Linear(hidden, hidden // 2), nn.ELU(), nn.Linear(hidden // 2, 1))

        self.h0, self.h1 = head(), head()
        if dragon:
            self.prop = nn.Linear(hidden, 1)
            self.eps = nn.Parameter(torch.zeros(1))      # targeted-regularisation perturbation

    def forward(self, x):
        z = self.trunk(x)
        out = dict(l0=self.h0(z).squeeze(-1), l1=self.h1(z).squeeze(-1))
        if self.dragon:
            out["e"] = self.prop(z).squeeze(-1)
        return out


class DeepUplift:
    """kind='tarnet' : shared trunk + two outcome heads.
    kind='dragonnet': + propensity head and targeted regularisation (Shi et al., 2019)."""

    def __init__(self, kind: str = "tarnet", hidden: int = 64, epochs: int = 60, batch_size: int = 2048,
                 lr: float = 1e-3, weight_decay: float = 1e-4, alpha: float = 1.0, beta: float = 1.0,
                 val_frac: float = 0.15, patience: int = 10, seed: int = 0):
        assert kind in ("tarnet", "dragonnet")
        self.kind, self.hidden, self.epochs, self.bs = kind, hidden, epochs, batch_size
        self.lr, self.wd, self.alpha, self.beta = lr, weight_decay, alpha, beta
        self.val_frac, self.patience, self.seed = val_frac, patience, seed
        self.dev = get_device()
        self.name = "TARNet" if kind == "tarnet" else "DragonNet"
        self.history: list[dict] = []
        self.net = None

    def _loss(self, out, t, y):
        logit = torch.where(t == 1, out["l1"], out["l0"])
        loss = F.binary_cross_entropy_with_logits(logit, y)
        if self.kind == "dragonnet":
            e_logit = out["e"]
            loss_prop = F.binary_cross_entropy_with_logits(e_logit, t)
            e = torch.sigmoid(e_logit).clamp(0.05, 0.95)
            y_hat = torch.sigmoid(logit)
            h = t / e - (1 - t) / (1 - e)
            y_tilde = y_hat + self.net.eps * h
            tarreg = ((y - y_tilde) ** 2).mean()
            loss = loss + self.alpha * loss_prop + self.beta * tarreg
        return loss

    def fit(self, X, T, Y):
        set_seed(self.seed)
        X = np.asarray(X, np.float32)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Xt = torch.as_tensor((X - self.mu) / self.sd, device=self.dev)
        Tt = torch.as_tensor(np.asarray(T), dtype=torch.float32, device=self.dev)
        Yt = torch.as_tensor(np.asarray(Y), dtype=torch.float32, device=self.dev)
        n = len(Xt)
        perm = torch.randperm(n, device=self.dev)
        nv = int(n * self.val_frac)
        vi, ti = perm[:nv], perm[nv:]
        self.net = _Net(X.shape[1], self.hidden, self.kind == "dragonnet").to(self.dev)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        best, best_state, bad = np.inf, None, 0
        for ep in range(self.epochs):
            self.net.train()
            sh = ti[torch.randperm(len(ti), device=self.dev)]
            tot = 0.0
            for i in range(0, len(sh), self.bs):
                b = sh[i:i + self.bs]
                opt.zero_grad()
                loss = self._loss(self.net(Xt[b]), Tt[b], Yt[b])
                loss.backward()
                opt.step()
                tot += loss.item() * len(b)
            self.net.eval()
            with torch.no_grad():
                vloss = self._loss(self.net(Xt[vi]), Tt[vi], Yt[vi]).item()
            self.history.append(dict(epoch=ep, train=tot / len(sh), val=vloss))
            if vloss < best - 1e-6:
                best, bad = vloss, 0
                best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.net.load_state_dict(best_state)
        self.net.eval()
        log_mem(self.name)
        log.info("%s trained %d epochs, best val loss %.5f", self.name, len(self.history), best)
        return self

    @torch.no_grad()
    def predict_outcomes(self, X):
        X = np.asarray(X, np.float32)
        x = torch.as_tensor((X - self.mu) / self.sd, device=self.dev)
        out = self.net(x)
        return torch.sigmoid(out["l0"]).cpu().numpy(), torch.sigmoid(out["l1"]).cpu().numpy()

    def predict(self, X):
        p0, p1 = self.predict_outcomes(X)
        return p1 - p0

    # ---- persistence
    def save(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(state=self.net.state_dict(), mu=self.mu, sd=self.sd, kind=self.kind, hidden=self.hidden,
                        d_in=len(self.mu)), path)

    @classmethod
    def load(cls, path: str | Path):
        ck = torch.load(path, map_location=get_device(), weights_only=False)
        m = cls(ck["kind"], hidden=ck["hidden"])
        m.mu, m.sd = ck["mu"], ck["sd"]
        m.net = _Net(ck["d_in"], ck["hidden"], ck["kind"] == "dragonnet").to(m.dev)
        m.net.load_state_dict(ck["state"])
        m.net.eval()
        return m
