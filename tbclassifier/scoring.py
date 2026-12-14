"""Shared data loading + FP-reduction strategy transforms for v14 experiments."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree


def load_features_full(config):
    """Return parallel arrays: X, y, slides, splits, patches, gx, gy, types."""
    feat_dir = Path(config["data"]["feature_dir"])
    df = pd.read_csv(config["data"]["records_csv"])
    meta = {str(r["patch_name"]): (str(r["slide_id"]), str(r["split"])) for _, r in df.iterrows()}
    X, y = [], []
    slides, splits, patches = [], [], []
    gx, gy, types = [], [], []
    for f in sorted(feat_dir.glob("*.pt")):
        d = torch.load(f, map_location="cpu", weights_only=False)
        if "features" not in d:
            continue
        slide, split = meta.get(d["patch"], ("?", "?"))
        n = len(d["labels"])
        X.append(d["features"]); y.append(d["labels"])
        slides += [slide] * n; splits += [split] * n; patches += [d["patch"]] * n
        gx.append(d["gx"]); gy.append(d["gy"])
        t = d.get("type")
        types.append(np.asarray(t) if t is not None else np.full(n, -1, dtype=np.int64))
    X = np.concatenate(X, 0).astype(np.float32)
    y = np.concatenate(y, 0).astype(np.int64)
    gx = np.concatenate(gx, 0).astype(np.float32)
    gy = np.concatenate(gy, 0).astype(np.float32)
    types = np.concatenate(types, 0).astype(np.int64)
    return X, y, slides, splits, patches, gx, gy, types


@torch.no_grad()
def predict(head, X, batch=2048, device="cuda"):
    logits = []
    for i in range(0, len(X), batch):
        lo, _ = head(torch.tensor(X[i:i + batch], device=device))
        logits.append(lo.cpu())
    logits = torch.cat(logits).numpy()
    probs = 1.0 / (1.0 + np.exp(-logits))
    return logits, probs


def fit_temperature(logits, y, lo=0.5, hi=20.0, step=0.2):
    best = (float("inf"), 1.0)
    for T in np.arange(lo, hi + 1e-9, step):
        p = 1.0 / (1.0 + np.exp(-logits / T))
        p = np.clip(p, 1e-6, 1 - 1e-6)
        nll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        if nll < best[0]:
            best = (nll, float(T))
    return best[1]


def youden_threshold(y, p):
    from sklearn.metrics import roc_curve
    fpr, tpr, thrs = roc_curve(y, p)
    j = tpr - fpr
    idx = int(np.argmax(j))
    return float(thrs[idx]) if idx < len(thrs) else 0.5


def spatial_rescore(patches, gx, gy, probs, radius=40.0):
    """Re-score each nucleus by blending its prob with the mean prob of neighbors."""
    sc = np.zeros_like(probs)
    for pname in sorted(set(patches)):
        m = np.array([pp == pname for pp in patches])
        pts = np.stack([gx[m], gy[m]], axis=1)
        pr = probs[m]
        if len(pr) <= 1:
            sc[m] = pr
            continue
        tree = cKDTree(pts)
        support = np.empty_like(pr)
        for i in range(len(pr)):
            nbr = tree.query_ball_point(pts[i], r=radius)
            support[i] = pr[nbr].mean() if nbr else pr[i]
        sc[m] = np.clip(pr * (0.5 + 0.5 * support), 0.0, 1.0)
    return sc


def apply_strategy(config, logits, probs, y, splits, patches, gx, gy, types):
    """Return (final_score, keep_mask, extra_info)."""
    strategy = config["eval"].get("strategy", "standard")
    tr = np.array([s == "train" for s in splits])
    keep = np.ones(len(y), dtype=bool)
    extra = {}
    if strategy == "standard":
        sc = probs
    elif strategy == "calibrate":
        T = fit_temperature(logits[tr], y[tr])
        sc = 1.0 / (1.0 + np.exp(-logits / T))
        extra = {"temperature": T}
    elif strategy == "tumor_type":
        tt = int(config["eval"].get("tumor_type", config["hovernet"].get("tumor_type", 1)))
        keep = (types == tt)
        sc = probs
        extra = {"tumor_type": tt, "kept_frac": float(keep.mean())}
    elif strategy == "spatial":
        radius = float(config["eval"].get("spatial_radius", 40.0))
        sc = spatial_rescore(patches, gx, gy, probs, radius)
        extra = {"radius": radius}
    elif strategy == "nms":
        sc = probs
    else:
        raise ValueError(f"unknown strategy: {strategy}")
    return sc, keep, extra
