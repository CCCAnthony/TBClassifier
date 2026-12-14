"""Unified v14 visualization: training curves + strategy-specific heatmaps."""
from __future__ import annotations

from .data import read_records

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy import ndimage
from scipy.ndimage import gaussian_filter

from .data import patch_boxes
from .model import ProjectionHead
from .scoring import apply_strategy, load_features_full, predict


def plot_training(config, out_dir):
    log = Path(config["out"]["root"]) / "train_log.jsonl"
    if not log.exists():
        return
    rows = [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not rows:
        return
    epochs = [r["epoch"] for r in rows]
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 4.5))
    plt.plot(epochs, [r.get("loss", r.get("train_loss", 0)) for r in rows], label="train loss")
    plt.xlabel("epoch"); plt.ylabel("loss"); plt.legend(); plt.grid(True)
    plt.tight_layout(); plt.savefig(out / "train_loss.png", dpi=150); plt.close()
    plt.figure(figsize=(7, 4.5))
    plt.plot(epochs, [r["val_auroc"] for r in rows], marker=".", label="val AUROC")
    plt.xlabel("epoch"); plt.ylabel("AUROC"); plt.legend(); plt.grid(True)
    plt.tight_layout(); plt.savefig(out / "val_auroc.png", dpi=150); plt.close()


def region_heatmap(gx, gy, probs, region_max=128, size=512):
    acc = np.zeros((size, size), dtype=np.float32)
    cnt = np.zeros((size, size), dtype=np.float32)
    for x, y, p in zip(gx, gy, probs):
        x0 = max(0, int(x - region_max / 2)); y0 = max(0, int(y - region_max / 2))
        x1 = min(size, x0 + region_max); y1 = min(size, y0 + region_max)
        x0 = max(0, x1 - region_max); y0 = max(0, y1 - region_max)
        acc[y0:y1, x0:x1] += float(p)
        cnt[y0:y1, x0:x1] += 1.0
    return acc / np.maximum(cnt, 1e-6)


def gaussian_density(gx, gy, probs, sigma, size=512):
    acc = np.zeros((size, size), dtype=np.float32)
    for x, y, p in zip(gx, gy, probs):
        xi = int(round(x)); yi = int(round(y))
        if 0 <= yi < size and 0 <= xi < size:
            acc[yi, xi] += float(p)
    return gaussian_filter(acc, sigma=sigma)


def _draw_gt(ax, boxes):
    for (x, y, w, h) in boxes:
        ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, edgecolor="lime", lw=2))


@torch.no_grad()
def run_viz(config, checkpoint, out_dir, num_patches=10, thr=0.5):
    device = "cuda"
    strategy = config["eval"].get("strategy", "standard")
    plot_training(config, out_dir)
    X, y, slides, splits, patches, gx, gy, types = load_features_full(config)
    head = ProjectionHead(in_dim=X.shape[1], hidden=int(config["model"]["hidden_dim"])).to(device)
    head.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["model"], strict=False)
    head.eval()
    logits, probs = predict(head, X)
    sc, keep, extra = apply_strategy(config, logits, probs, y, splits, patches, gx, gy, types)

    df = read_records(config)
    boxes_map = patch_boxes(config)
    region_max = int(config["data"]["region_max"])
    tt = int(config["eval"].get("tumor_type", config["hovernet"].get("tumor_type", 1)))
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    shown = 0
    for _, rec in df.iterrows():
        if rec["split"] != "val":
            continue
        name = str(rec["patch_name"])
        boxes = boxes_map.get(name, [])
        if not boxes:
            continue
        m = np.array([pp == name for pp in patches])
        if m.sum() == 0:
            continue
        img = np.asarray(Image.open(rec["image_path"]).convert("RGB"))
        px, py, psc = gx[m], gy[m], sc[m]
        if strategy == "calibrate":
            psc = probs[m]  # temperature scaling is monotonic; show raw scores for spatial structure
        if strategy == "tumor_type":
            pt = types[m]
            sel = (pt == tt)
            px, py, psc = px[sel], py[sel], psc[sel]
        stem = out / name
        stem.mkdir(parents=True, exist_ok=True)

        # original patch + GT
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(img)
        _draw_gt(ax, boxes)
        ax.set_title(f"{name}  original patch + GT bbox")
        ax.axis("off")
        fig.tight_layout(); fig.savefig(stem / "original_patch.png", dpi=150); plt.close(fig)

        if strategy == "nms":
            sigma = float(config["eval"].get("nms_sigma", 20.0))
            thr_n = float(config["eval"].get("nms_thr", 0.5))
            min_size = int(config["eval"].get("nms_min_size", 3))
            hm = gaussian_density(px, py, psc, sigma)
            mx = hm.max()
            hmn = hm / mx if mx > 0 else hm
            binm = (hmn >= thr_n)
            lab, ncomp = ndimage.label(binm)
            comps = []
            for cid in range(1, ncomp + 1):
                ys, xs = np.where(lab == cid)
                if len(ys) < min_size:
                    continue
                comps.append((xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1))
            fig, ax = plt.subplots(figsize=(6, 6))
            ax.imshow(img)
            ax.imshow(hm, cmap="jet", alpha=0.5, vmin=0.0, vmax=max(hm.max(), 1e-6))
            _draw_gt(ax, boxes)
            for (cx, cy, cw, ch) in comps:
                ax.add_patch(plt.Rectangle((cx, cy), cw, ch, fill=False, edgecolor="red", lw=1.5))
            ax.set_title(f"{name}  NMS density + components + GT")
            ax.axis("off")
            fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, max(hm.max(), 1e-6)), cmap="jet"),
                         ax=ax, fraction=0.046)
            fig.tight_layout(); fig.savefig(stem / "nms_regions.png", dpi=150); plt.close(fig)
        else:
            hm = region_heatmap(px, py, psc, region_max=region_max)
            hm_smooth = gaussian_filter(hm, sigma=region_max / 4.0)
            fig, ax = plt.subplots(figsize=(6, 6))
            ax.imshow(img)
            ax.imshow(hm, cmap="jet", alpha=0.5, vmin=0.0, vmax=1.0)
            _draw_gt(ax, boxes)
            ax.set_title(f"{name}  {strategy} region heatmap + GT")
            ax.axis("off")
            fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap="jet"), ax=ax, fraction=0.046)
            fig.tight_layout(); fig.savefig(stem / "region_heatmap.png", dpi=150); plt.close(fig)
            fig, ax = plt.subplots(figsize=(5.5, 5.5))
            ax.imshow(hm, cmap="jet", vmin=0.0, vmax=1.0)
            _draw_gt(ax, boxes)
            ax.set_title("region heatmap only + GT")
            fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap="jet"), ax=ax, fraction=0.046)
            fig.tight_layout(); fig.savefig(stem / "region_heatmap_only.png", dpi=150); plt.close(fig)
            fig, ax = plt.subplots(figsize=(6, 6))
            ax.imshow(img)
            ax.imshow(hm_smooth, cmap="jet", alpha=0.5, vmin=0.0, vmax=1.0)
            _draw_gt(ax, boxes)
            ax.set_title(f"{name}  interpolated heatmap + GT")
            ax.axis("off")
            fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap="jet"), ax=ax, fraction=0.046)
            fig.tight_layout(); fig.savefig(stem / "region_heatmap_interp.png", dpi=150); plt.close(fig)
        shown += 1
        if shown >= num_patches:
            break
    print(f"[viz] saved {shown} patch visualizations -> {out}")
    return out
