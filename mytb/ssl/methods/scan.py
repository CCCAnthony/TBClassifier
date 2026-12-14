from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans
from tqdm import trange

from ..models import SCANHead
from ..losses import scan_loss
from ..utils import l2_normalize_np, minibatches


def run_scan(features: np.ndarray, coords: np.ndarray, slide_names: np.ndarray, cfg: dict, out_dir: Path, device):
    seed = int(cfg["seed"])
    k = int(cfg["num_clusters"])
    tc = cfg["training"]
    sc = cfg["scan"]
    batch_size = int(tc["batch_size"])
    epochs = int(tc["epochs"])
    lr = float(tc["lr"])
    wd = float(tc["weight_decay"])

    x_np = l2_normalize_np(features.astype(np.float32))
    n = len(x_np)

    nn_k = min(int(sc["knn_k"]) + 1, n)
    nbrs = NearestNeighbors(n_neighbors=nn_k, metric="cosine", n_jobs=-1).fit(x_np)
    neighbor_idx = nbrs.kneighbors(x_np, return_distance=False)[:, 1:]

    x = torch.from_numpy(x_np).to(device)
    head = SCANHead(x.shape[1], k).to(device)
    if bool(sc.get("kmeans_warm_start", True)):
        km = KMeans(n_clusters=k, random_state=seed, n_init=20).fit(x_np)
        centers = km.cluster_centers_.astype(np.float32)
        centers /= np.clip(np.linalg.norm(centers, axis=1, keepdims=True), 1e-12, None)
        with torch.no_grad():
            head.linear.weight.copy_(torch.from_numpy(centers).to(device) * 10.0)
            head.linear.bias.zero_()
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    rng = np.random.default_rng(seed)

    history = []
    head.train()
    for ep in trange(epochs, desc="SCAN"):
        ep_losses = []
        for idx in minibatches(n, batch_size, rng):
            idx_t = torch.as_tensor(idx, device=device, dtype=torch.long)
            choices = rng.integers(0, neighbor_idx.shape[1], size=len(idx))
            nei = neighbor_idx[idx, choices]
            nei_t = torch.as_tensor(nei, device=device, dtype=torch.long)

            la = head(x[idx_t])
            ln = head(x[nei_t])
            loss, cons, ent = scan_loss(la, ln, float(sc["entropy_weight"]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_losses.append(float(loss.detach().cpu()))
        history.append(float(np.mean(ep_losses)))

    # SCAN self-label refinement: train only on high-confidence predictions.
    self_epochs = int(sc.get("selflabel_epochs", 0))
    conf_thr = float(sc.get("confidence_threshold", 0.9))
    for _ in trange(self_epochs, desc="SCAN self-label", leave=False):
        head.eval()
        with torch.no_grad():
            probs = F.softmax(head(x), dim=1)
            conf, pseudo = probs.max(dim=1)
            keep = torch.where(conf >= conf_thr)[0].detach().cpu().numpy()
        if len(keep) == 0:
            break
        head.train()
        for idx in minibatches(len(keep), batch_size, rng):
            actual = keep[idx]
            actual_t = torch.as_tensor(actual, device=device, dtype=torch.long)
            logits = head(x[actual_t])
            loss = F.cross_entropy(logits, pseudo[actual_t])
            opt.zero_grad()
            loss.backward()
            opt.step()

    head.eval()
    with torch.no_grad():
        logits = head(x)
        probs = F.softmax(logits, dim=1).cpu().numpy().astype(np.float32)
        labels = probs.argmax(axis=1).astype(np.int64)

    torch.save({"state_dict": head.state_dict(), "input_dim": x.shape[1], "num_clusters": k}, out_dir / "model.pt")
    return {
        "latent": x_np.astype(np.float32),
        "labels": labels,
        "probabilities": probs,
        "history": history,
        "extra": {"knn_k": int(sc["knn_k"]), "kmeans_warm_start": bool(sc.get("kmeans_warm_start", True)), "selflabel_threshold": conf_thr},
    }
