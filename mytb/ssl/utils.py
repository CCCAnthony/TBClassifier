from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    if str(name).lower().startswith("cuda") and torch.cuda.is_available():
        return torch.device(name)
    return torch.device("cpu")


def l2_normalize_np(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(n, 1e-12, None)


def feature_augment(x: torch.Tensor, dropout_p: float, noise_std: float) -> torch.Tensor:
    out = F.dropout(x, p=dropout_p, training=True)
    if noise_std > 0:
        out = out + torch.randn_like(out) * noise_std
    return out


def minibatches(n: int, batch_size: int, rng: np.random.Generator):
    order = rng.permutation(n)
    for start in range(0, n, batch_size):
        yield order[start:start + batch_size]


def kmeans_labels(z: np.ndarray, k: int, seed: int):
    km = KMeans(n_clusters=k, random_state=seed, n_init=20)
    labels = km.fit_predict(z)
    centers = km.cluster_centers_.astype(np.float32)
    return labels.astype(np.int64), centers


def centroid_probabilities(z: np.ndarray, labels: np.ndarray, k: int, temperature: float = 0.1):
    z = l2_normalize_np(z.astype(np.float32))
    centers = []
    for c in range(k):
        idx = np.where(labels == c)[0]
        if len(idx) == 0:
            centers.append(np.zeros(z.shape[1], dtype=np.float32))
        else:
            v = z[idx].mean(axis=0)
            v = v / max(np.linalg.norm(v), 1e-12)
            centers.append(v.astype(np.float32))
    centers = np.stack(centers, axis=0)
    logits = z @ centers.T / temperature
    logits = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs = probs / np.clip(probs.sum(axis=1, keepdims=True), 1e-12, None)
    return probs.astype(np.float32), centers


def save_json(obj: Dict, path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
