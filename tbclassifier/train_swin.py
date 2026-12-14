"""v15_d: fine-tune Swin-B (pretrained, 4-channel) on nucleus-region crops."""
from __future__ import annotations

from .data import read_records

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

from .model import SwinClassifier
from .stain import build_4channel, normalize_4channel


def ensure_patches4ch(config):
    """Precompute 4-channel [R,G,B,H] float16 .npy per patch once (avoid repeated Macenko)."""
    df = read_records(config)
    out = Path(config["out"]["root"]) / "patches4ch"
    out.mkdir(parents=True, exist_ok=True)
    todo = 0
    for _, r in df.iterrows():
        name = str(r["patch_name"])
        dst = out / f"{name}.npy"
        if dst.exists():
            continue
        img = np.asarray(Image.open(str(r["image_path"])).convert("RGB"))
        arr4 = build_4channel(img)
        np.save(dst, arr4.astype(np.float16))
        todo += 1
    print(f"[patches4ch] precomputed {todo} patches -> {out}")
    return out


def supcon_loss(proj_feats, labels, tau=0.1):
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


class NucleusDataset(Dataset):
    def __init__(self, records, img_map, patch4_dir, crop=128, img_size=128, cache_size=128):
        self.records = records  # list of (patch, x, y, label)
        self.img_map = img_map
        self.patch4_dir = patch4_dir
        self.crop = crop
        self.img_size = img_size
        self.cache = {}
        self.cache_size = cache_size

    def __len__(self):
        return len(self.records)

    def _arr4(self, patch):
        arr4 = self.cache.get(patch)
        if arr4 is None:
            arr4 = np.load(self.patch4_dir / f"{patch}.npy").astype(np.float32)
            if len(self.cache) >= self.cache_size:
                self.cache.pop(next(iter(self.cache)))
            self.cache[patch] = arr4
        return arr4

    def __getitem__(self, i):
        patch, x, y, label = self.records[i]
        arr4 = self._arr4(patch)
        x0 = int(round(x - self.crop / 2)); y0 = int(round(y - self.crop / 2))
        x0 = max(0, min(x0, 512 - self.crop)); y0 = max(0, min(y0, 512 - self.crop))
        c = arr4[y0:y0 + self.crop, x0:x0 + self.crop]
        t = normalize_4channel(c).unsqueeze(0)
        if self.img_size != self.crop:
            t = F.interpolate(t, size=(self.img_size, self.img_size),
                              mode="bilinear", align_corners=False)
        t = t[0]
        return t, torch.tensor(label, dtype=torch.float32)


def build_records(config):
    src = Path(config["data"]["source_feature_dir"])
    df = read_records(config)
    img_map = {str(r["patch_name"]): str(r["image_path"]) for _, r in df.iterrows()}
    split_map = {str(r["patch_name"]): str(r["split"]) for _, r in df.iterrows()}
    recs = {"train": [], "val": [], "test": []}
    for f in sorted(src.glob("*.pt")):
        d = torch.load(f, map_location="cpu", weights_only=False)
        if "gx" not in d or "labels" not in d:
            continue
        sp = split_map.get(d["patch"])
        if sp not in recs:
            continue
        for x, y, lb in zip(d["gx"], d["gy"], d["labels"]):
            recs[sp].append((d["patch"], float(x), float(y), int(lb)))
    return recs, img_map


@torch.no_grad()
def _auroc(model, dataset, batch=128, device="cuda"):
    model.eval()
    ps, ys = [], []
    loader = DataLoader(dataset, batch_size=batch, shuffle=False, num_workers=4)
    for xb, yb in loader:
        xb = xb.to(device)
        logits, _ = model(xb)
        ps.append(torch.sigmoid(logits).cpu())
        ys.append(yb)
    ps = torch.cat(ps).numpy(); ys = torch.cat(ys).numpy()
    return roc_auc_score(ys, ps) if len(set(ys)) > 1 else float("nan")


def run_train_swin(config):
    device = "cuda"
    seed = int(config["train"]["seed"])
    torch.manual_seed(seed); np.random.seed(seed)
    recs, img_map = build_records(config)
    patch4_dir = ensure_patches4ch(config)
    img_size = int(config["model"]["img_size"])
    tr_ds = NucleusDataset(recs["train"], img_map, patch4_dir, img_size=img_size)
    va_ds = NucleusDataset(recs["val"], img_map, patch4_dir, img_size=img_size)
    print(f"nuclei train={len(tr_ds)} val={len(va_ds)} test={len(recs['test'])}")

    if not len(tr_ds) or not len(va_ds):
        raise ValueError("Both train and validation nucleus caches must be nonempty.")
    model = SwinClassifier(config).to(device)
    batch = int(config["train"]["batch_size"])
    epochs = int(config["train"]["epochs"])
    lr_bb = float(config["train"].get("lr_backbone", 2e-5))
    lr_hd = float(config["train"].get("lr_head", 1e-4))
    tau = float(config["train"]["supcon_temperature"])
    w_sc = float(config["train"]["supcon_weight"])
    pos_w = torch.tensor([float(config["train"]["pos_weight"])], device=device)
    opt = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": lr_bb},
        {"params": model.head.parameters(), "lr": lr_hd},
    ])
    scaler = torch.cuda.amp.GradScaler(enabled=True)
    loader = DataLoader(tr_ds, batch_size=batch, shuffle=True, num_workers=4,
                        drop_last=True, persistent_workers=True)
    out = Path(config["out"]["root"]); out.mkdir(parents=True, exist_ok=True)
    log = (out / "train_log.jsonl").open("w", encoding="utf-8")
    best = -1.0
    for epoch in range(epochs):
        model.train()
        tot = tot_ce = tot_sc = 0.0
        t0 = time.time(); nsteps = 0
        for xb, yb in loader:
            xb = xb.to(device); yb = yb.to(device)
            with torch.cuda.amp.autocast(enabled=True):
                logits, z = model(xb)
                ce = F.binary_cross_entropy_with_logits(logits, yb, pos_weight=pos_w)
                z32 = z.float()
                sc = supcon_loss(z32, yb, tau=tau)
                loss = ce + w_sc * sc
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); opt.zero_grad()
            tot += loss.item(); tot_ce += ce.item()
            tot_sc += sc.item()
            nsteps += 1
        auc = _auroc(model, va_ds)
        row = {"epoch": epoch, "loss": tot / max(nsteps, 1), "loss_ce": tot_ce / max(nsteps, 1),
               "loss_supcon": tot_sc / max(nsteps, 1), "val_auroc": auc,
               "sec": round(time.time() - t0, 1)}
        log.write(json.dumps(row) + "\n"); log.flush()
        print(f"epoch {epoch:3d}  loss={row['loss']:.4f}  ce={row['loss_ce']:.4f}  "
              f"sc={row['loss_supcon']:.4f}  val_auroc={row['val_auroc']:.4f}  ({row['sec']}s)", flush=True)
        torch.save({"model": model.state_dict(), "epoch": epoch}, out / "checkpoint.pth")
        if auc == auc and auc > best:
            best = auc
            torch.save({"model": model.state_dict(), "epoch": epoch}, out / "best_checkpoint.pth")
    log.close()
    print(f"[train-swin] done  best_val_auroc={best:.4f}")
