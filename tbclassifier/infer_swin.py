"""v15_d: run fine-tuned Swin-B on nucleus crops -> probs, then spatial rescore + eval/viz."""
from __future__ import annotations

from .data import read_records

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from collections import OrderedDict
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

from .model import SwinClassifier
from .stain import build_4channel, normalize_4channel
from .scoring import spatial_rescore, youden_threshold
from .eval import (
    _binary, _slide_level, load_bd_gt, _plots, _plot_slide_scatter, _plot_bd_confusion,
)


def _f1_threshold(y, p):
    from sklearn.metrics import f1_score
    best = (0.0, 0.5)
    for t in np.linspace(float(p.min()), float(p.max()), 400):
        f = f1_score(y, (p >= t).astype(int))
        if f > best[0]:
            best = (f, float(t))
    return best[1]


def infer(config, crop=128):
    device = "cuda"
    model = SwinClassifier(config, load_pretrained=False).to(device)
    checkpoint = config["model"].get("checkpoint") or str(Path(config["out"]["root"]) / "best_checkpoint.pth")
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["model"], strict=True)
    from .train_swin import ensure_patches4ch
    ensure_patches4ch(config)
    model.eval()
    img_size = int(config["model"]["img_size"])
    src = Path(config["data"]["source_feature_dir"])
    patch4_dir = Path(config["out"]["root"]) / "patches4ch"
    df = read_records(config)
    img_map = {str(r["patch_name"]): str(r["image_path"]) for _, r in df.iterrows()}
    slide_map = {str(r["patch_name"]): str(r["slide_id"]) for _, r in df.iterrows()}
    split_map = {str(r["patch_name"]): str(r["split"]) for _, r in df.iterrows()}
    probs, labels, slides, splits, patches, gx, gy, types = [], [], [], [], [], [], [], []
    cache = OrderedDict()
    for f in sorted(src.glob("*.pt")):
        d = torch.load(f, map_location="cpu", weights_only=False)
        if "gx" not in d or "labels" not in d:
            continue
        pname = d["patch"]
        if pname not in split_map:
            continue
        gx_p, gy_p, lab_p = d["gx"], d["gy"], d["labels"]
        n = len(lab_p)
        if n == 0:
            continue
        arr4 = cache.get(pname)
        if arr4 is None:
            arr4 = np.load(patch4_dir / f"{pname}.npy").astype(np.float32)
            cache[pname] = arr4
            if len(cache) > 32:
                cache.popitem(last=False)
        crops = []
        for x, y in zip(gx_p, gy_p):
            cx, cy = float(x), float(y)
            x0 = int(round(cx - crop / 2)); y0 = int(round(cy - crop / 2))
            x0 = max(0, min(x0, 512 - crop)); y0 = max(0, min(y0, 512 - crop))
            t = normalize_4channel(arr4[y0:y0 + crop, x0:x0 + crop]).unsqueeze(0)
            if img_size != crop:
                t = F.interpolate(t, size=(img_size, img_size), mode="bilinear", align_corners=False)
            crops.append(t)
        ps = []
        with torch.no_grad():
            for i in range(0, len(crops), 128):
                xb = torch.cat(crops[i:i + 128], 0).to(device)
                lo, _ = model(xb)
                ps.append(torch.sigmoid(lo).cpu())
        p = torch.cat(ps).numpy()
        sp, sl = split_map[pname], slide_map[pname]
        probs.append(p); labels.append(lab_p)
        slides += [sl] * n; splits += [sp] * n; patches += [pname] * n
        gx.append(gx_p); gy.append(gy_p)
        typ = d.get("type")
        types.append(np.asarray(typ) if typ is not None else np.zeros(n, np.int64))
    if not probs:
        raise ValueError(f"No usable nucleus caches found in {src}; run prepare-nuclei first.")
    probs = np.concatenate(probs); labels = np.concatenate(labels).astype(np.int64)
    gx = np.concatenate(gx).astype(np.float32); gy = np.concatenate(gy).astype(np.float32)
    types = np.concatenate(types).astype(np.int64)
    return probs, labels, slides, splits, patches, gx, gy, types


def run_eval_swin(config, split="val", out_dir=None):
    probs, y, slides, splits, patches, gx, gy, types = infer(config)
    keep = np.ones(len(y), dtype=bool)
    sc = spatial_rescore(patches, gx, gy, probs, radius=float(config["eval"].get("spatial_radius", 40.0)))
    tr = np.array([s == "train" for s in splits])
    if len(np.unique(y[tr])) != 2:
        raise ValueError("Evaluation requires cached train nuclei from both classes for threshold calibration.")
    youden = youden_threshold(y[tr], sc[tr])
    f1t = _f1_threshold(y[tr], sc[tr])
    m = np.array([s == split for s in splits])
    ys, pss = y[m], sc[m]
    if not len(ys):
        raise ValueError(f"No cached nuclei for split {split!r}; check records and prepare-nuclei.")
    auroc = roc_auc_score(ys, pss) if len(set(ys)) > 1 else float("nan")
    ap = average_precision_score(ys, pss)
    m05 = _binary(ys, pss, 0.5); myou = _binary(ys, pss, youden); mf1 = _binary(ys, pss, f1t)
    bd_gt = load_bd_gt(config)
    slide_metrics, slide_score = _slide_level(slides, sc, splits, bd_gt)
    from .region_eval import evaluate_regions
    from .data import patch_boxes
    records = read_records(config)
    names = set(records.loc[records["split"] == split, "patch_name"].astype(str))
    boxes = {k: v for k, v in patch_boxes(config).items() if k in names}
    region_metrics = evaluate_regions(np.asarray(patches)[m], gx[m], gy[m], sc[m], boxes,
                                      **config["eval"].get("region", {}))
    result = {
        "strategy": "swin_finetune_spatial", "split": split,
        "n": int(len(ys)), "pos": int(ys.sum()),
        "auroc": auroc, "ap": ap, "youden_thr": youden, "f1_thr": f1t,
        "at_0.5": m05, "at_youden": myou, "at_f1": mf1, "slide": slide_metrics,
        "region": region_metrics,
    }
    print(json.dumps(result, indent=2))
    if out_dir is not None:
        p = Path(out_dir); p.mkdir(parents=True, exist_ok=True)
        _plots(ys, pss, auroc, ap, mf1, p)
        _plot_slide_scatter(slide_score, bd_gt, p / "slide_scatter.png")
        if "bd_kappa" in slide_metrics:
            _plot_bd_confusion(slide_score, bd_gt, slide_metrics["bd_t1"],
                               slide_metrics["bd_t2"], p / "bd_confusion.png")
        (p / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"metrics -> {p}")
    return result


def run_viz_swin(config, out_dir, num_patches=50, split="val"):
    probs, y, slides, splits, patches, gx, gy, types = infer(config)
    sc = spatial_rescore(patches, gx, gy, probs, radius=float(config["eval"].get("spatial_radius", 40.0)))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .data import patch_boxes

    df = read_records(config)
    boxes_map = patch_boxes(config)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    region_max = int(config["data"]["region_max"])
    shown = 0
    for _, rec in df.iterrows():
        if str(rec["split"]) != split or shown >= num_patches:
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
        from .viz import region_heatmap
        hm = region_heatmap(px, py, psc, region_max=region_max)
        stem = out / name; stem.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(img)
        for (x, y, w, h) in boxes:
            ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, edgecolor="lime", lw=2))
        ax.set_title(f"{name}  original + GT")
        ax.axis("off")
        fig.tight_layout(); fig.savefig(stem / "original_patch.png", dpi=150); plt.close(fig)
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(img)
        ax.imshow(hm, cmap="jet", alpha=0.5, vmin=0.0, vmax=1.0)
        for (x, y, w, h) in boxes:
            ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, edgecolor="lime", lw=2))
        ax.set_title(f"{name}  Swin spatial heatmap + GT")
        ax.axis("off")
        fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap="jet"), ax=ax, fraction=0.046)
        fig.tight_layout(); fig.savefig(stem / "region_heatmap.png", dpi=150); plt.close(fig)
        shown += 1
    print(f"[viz-swin] saved {shown} patches -> {out}")
