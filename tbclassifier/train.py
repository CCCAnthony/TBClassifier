"""Train the budding head (SupCon projection + classifier) on cached nucleus-region UNI features."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from .model import ProjectionHead


def supcon_loss(proj_feats, labels, tau=0.1):
    """Supervised contrastive loss: same-label nuclei are positives, diff-label are negatives."""
    D = proj_feats.shape[-1]
    f = F.normalize(proj_feats, dim=-1).reshape(-1, D)
    y = labels.reshape(-1)
    sim = torch.matmul(f, f.T) / tau
    mask = torch.eye(len(f), device=f.device, dtype=torch.bool)
    sim = sim.masked_fill(mask, float("-inf"))
    pos_mask = (y.unsqueeze(0) == y.unsqueeze(1)) & ~mask
    exp = torch.exp(sim)
    sum_all = exp.sum(dim=1, keepdim=True)
    sum_pos = (exp * pos_mask.float()).sum(dim=1, keepdim=True)
    loss = -torch.log((sum_pos + 1e-8) / (sum_all + 1e-8))
    has_pos = pos_mask.sum(dim=1) > 0
    return loss[has_pos].mean() if has_pos.any() else torch.tensor(0.0, device=f.device)


def load_features(config):
    feat_dir = Path(config["data"]["feature_dir"])
    df = pd.read_csv(config["data"]["records_csv"])
    meta = {str(r["patch_name"]): (str(r["slide_id"]), str(r["split"])) for _, r in df.iterrows()}
    feats, labels, slides, splits = [], [], [], []
    for f in sorted(feat_dir.glob("*.pt")):
        d = torch.load(f, map_location="cpu", weights_only=False)
        if "features" not in d:
            continue
        slide, split = meta.get(d["patch"], ("?", "?"))
        n = len(d["labels"])
        feats.append(d["features"])
        labels.append(d["labels"])
        slides += [slide] * n
        splits += [split] * n
    X = np.concatenate(feats, 0)
    y = np.concatenate(labels, 0)
    return X, y, slides, splits


@torch.no_grad()
def _auroc(head, X, y, batch=2048, device="cuda"):
    head.eval()
    ps = []
    for i in range(0, len(X), batch):
        logits, _ = head(torch.tensor(X[i:i + batch], device=device))
        ps.append(torch.sigmoid(logits).cpu())
    ps = torch.cat(ps).numpy()
    return roc_auc_score(y, ps) if len(set(y)) > 1 else float("nan")


def run_train(config):
    device = "cuda"
    seed = int(config["train"]["seed"])
    torch.manual_seed(seed); np.random.seed(seed)
    X, y, slides, splits = load_features(config)
    print(f"nuclei={len(X)}  pos_ratio={y.mean():.4f}")
    tr = np.array([s == "train" for s in splits])
    va = np.array([s == "val" for s in splits])
    Xtr, ytr = X[tr], y[tr]
    Xva, yva = X[va], y[va]
    print(f"train={len(Xtr)}  val={len(Xva)}  train_pos={ytr.mean():.4f}")

    head = ProjectionHead(in_dim=X.shape[1], hidden=int(config["model"]["hidden_dim"])).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=float(config["train"]["lr"]))
    pos_w = torch.tensor([float(config["train"]["pos_weight"])], device=device)
    tau = float(config["train"]["supcon_temperature"])
    w_sc = float(config["train"]["supcon_weight"])
    ds = TensorDataset(torch.tensor(Xtr), torch.tensor(ytr, dtype=torch.float32))
    loader = DataLoader(ds, batch_size=int(config["train"]["batch_size"]), shuffle=True)
    out = Path(config["out"]["root"])
    out.mkdir(parents=True, exist_ok=True)
    log = (out / "train_log.jsonl").open("w", encoding="utf-8")
    best = -1.0
    for epoch in range(int(config["train"]["epochs"])):
        head.train()
        tot = tot_ce = tot_sc = 0.0
        t0 = time.time()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits, z = head(xb)
            ce = F.binary_cross_entropy_with_logits(logits, yb, pos_weight=pos_w)
            sc = supcon_loss(z, yb, tau=tau)
            loss = ce + w_sc * sc
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); tot_ce += ce.item(); tot_sc += sc.item()
        n = max(len(loader), 1)
        auc = _auroc(head, Xva, yva)
        row = {"epoch": epoch, "loss": tot / n, "loss_ce": tot_ce / n,
               "loss_supcon": tot_sc / n, "val_auroc": auc,
               "sec": round(time.time() - t0, 1)}
        log.write(json.dumps(row) + "\n"); log.flush()
        print(f"epoch {epoch:3d}  loss={row['loss']:.4f}  ce={row['loss_ce']:.4f}  "
              f"sc={row['loss_supcon']:.4f}  val_auroc={row['val_auroc']:.4f}  ({row['sec']}s)", flush=True)
        torch.save({"model": head.state_dict(), "epoch": epoch}, out / "checkpoint.pth")
        if auc == auc and auc > best:
            best = auc
            torch.save({"model": head.state_dict(), "epoch": epoch}, out / "best_checkpoint.pth")
    log.close()
    print(f"[train] done  best_val_auroc={best:.4f}")
