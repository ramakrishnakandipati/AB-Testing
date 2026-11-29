"""Stage 1 - GPU multimodal creative representation (a SIMULATOR, not a real vision/text model).

The four creative attributes of the generator (room-area ratio, human face count, subject-line specificity, value-proposition clarity)
stand in for the output of a vision model and a text model.  A small fixed-weight PyTorch network (random but seeded projections)
turns them into a 16-d creative embedding, and two interpretable scores are derived from the attributes:

    architectural_clarity = room-area ratio * (1 - clutter)        clutter = min(faces / 4, 1) blended with (1 - room-area ratio)
    visual_copy_alignment  = cosine similarity of the visual and the text embedding halves, then rescaled to [0, 1]

`run(df, cfg)` checks that the scores separate the two factors, that they predict clicks and opens out-of-sample, and returns the
embedding-based AUC of a logistic probe.  `encode(df)` is reused by stage 6 and by the API/dashboard mockup simulator.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.utils.gpu_backend import get_device, get_logger, log_acceleration_status

log = get_logger("multimodal.encoder")
VISUAL = ["visual_room_area_ratio", "human_face_count"]
TEXT = ["subject_line_specificity_score", "value_proposition_clarity"]
EMB_DIM = 16


class CreativeEncoder(nn.Module):
    """Two fixed-weight towers (visual 2->8, text 2->8) with a tanh nonlinearity; weights are seeded, never trained."""

    def __init__(self, seed: int = 7):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.wv = nn.Parameter(torch.randn(2, EMB_DIM // 2, generator=g), requires_grad=False)
        self.wt = nn.Parameter(torch.randn(2, EMB_DIM // 2, generator=g), requires_grad=False)

    def forward(self, vis: torch.Tensor, txt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.tanh(vis @ self.wv), torch.tanh(txt @ self.wt)


def _attrs(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    vis = np.stack([df["visual_room_area_ratio"].to_numpy(float), df["human_face_count"].to_numpy(float) / 4.0], 1)
    txt = df[TEXT].to_numpy(float)
    return vis, txt


def encode(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Embeddings plus the two interpretable scores for each row (GPU when available)."""
    dev = get_device()
    vis, txt = (torch.as_tensor(x, device=dev, dtype=torch.float32) for x in _attrs(df))
    enc = CreativeEncoder().to(dev).eval()
    with torch.no_grad():
        ev, et = enc(vis, txt)
        emb = torch.cat([ev, et], 1)
        cos = torch.nn.functional.cosine_similarity(ev, et, dim=1)
    area = vis[:, 0]
    clutter = (0.5 * vis[:, 1] + 0.5 * (1 - area)).clamp(0, 1)
    arch = (area * (1 - clutter)).clamp(0, 1)
    align = ((cos + 1) / 2)
    return {"embedding": emb.cpu().numpy(), "architectural_clarity": arch.cpu().numpy(), "clutter": clutter.cpu().numpy(),
            "visual_copy_alignment": align.cpu().numpy()}


def with_scores(df: pd.DataFrame) -> pd.DataFrame:
    z = encode(df)
    out = df.copy()
    out["architectural_clarity"], out["clutter_score"], out["visual_copy_alignment"] = z["architectural_clarity"], z["clutter"], z["visual_copy_alignment"]
    return out


def run(df: pd.DataFrame, cfg: dict) -> dict:
    log_acceleration_status("multimodal.encoder")
    z = encode(df)
    d = df.assign(arch=z["architectural_clarity"], clutter=z["clutter"], align=z["visual_copy_alignment"])
    sep = {c: {"room_hero": float(d.loc[d.visual_room == 1, c].mean()), "lifestyle": float(d.loc[d.visual_room == 0, c].mean())}
           for c in ("arch", "clutter")}
    sep["align"] = {f"cell_{k}": float(d.loc[d.cell == k, "align"].mean()) for k in range(4)}
    out: dict = {"separation": sep, "embedding_dim": EMB_DIM, "note": "simulated encoder: fixed random towers over the generator's attributes"}
    X = np.concatenate([z["embedding"], d[["arch", "clutter", "align"]].to_numpy()], 1)
    idx_tr, idx_te = train_test_split(np.arange(len(d)), test_size=0.3, random_state=cfg["seed"], stratify=d.cell)
    for name, col in (("click", "clicked"), ("open", "opened")):
        clf = LogisticRegression(max_iter=500).fit(X[idx_tr], d[col].to_numpy()[idx_tr])
        out[f"probe_auc_{name}"] = float(roc_auc_score(d[col].to_numpy()[idx_te], clf.predict_proba(X[idx_te])[:, 1]))
    out["corr_arch_vs_click"] = float(np.corrcoef(d.arch, d.clicked)[0, 1])
    out["corr_specificity_vs_open"] = float(np.corrcoef(d.subject_line_specificity_score, d.opened)[0, 1])
    return out
