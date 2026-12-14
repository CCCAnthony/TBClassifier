"""Re-extract per-nucleus features with frozen Swin-B (reuse cached gx/gy/labels)."""
from __future__ import annotations

from .data import read_records

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from .model import SwinFeatureExtractor
from .stain import build_4channel, normalize_4channel


def run_extract_swin(config, crop=128):
    device = "cuda"
    model = SwinFeatureExtractor(config).to(device)
    src = Path(config["data"]["source_feature_dir"])
    out = Path(config["data"]["feature_dir"])
    out.mkdir(parents=True, exist_ok=True)
    df = read_records(config)
    img_map = {str(r["patch_name"]): str(r["image_path"]) for _, r in df.iterrows()}
    files = sorted(src.glob("*.pt"))
    done = {p.stem for p in out.glob("*.pt")}
    t0 = time.time()
    processed = 0
    for fi, f in enumerate(files):
        if f.stem in done:
            continue
        d = torch.load(f, map_location="cpu", weights_only=False)
        if "gx" not in d or "labels" not in d or len(d["gx"]) == 0:
            continue
        gx, gy = d["gx"], d["gy"]
        labels = d["labels"]
        types = d.get("type")
        img = np.asarray(Image.open(img_map[d["patch"]]).convert("RGB"))
        arr4 = build_4channel(img)
        crops = []
        for x, y in zip(gx, gy):
            cx, cy = float(x), float(y)
            x0 = int(round(cx - crop / 2)); y0 = int(round(cy - crop / 2))
            x0 = max(0, min(x0, 512 - crop)); y0 = max(0, min(y0, 512 - crop))
            c = arr4[y0:y0 + crop, x0:x0 + crop]
            t = normalize_4channel(c).unsqueeze(0)
            crops.append(F.interpolate(t, size=(int(config["model"]["img_size"]), int(config["model"]["img_size"])), mode="bilinear", align_corners=False))
        feats = []
        for i in range(0, len(crops), 64):
            xb = torch.cat(crops[i:i + 64], 0).to(device)
            feats.append(model(xb).cpu().numpy())
        feats = np.concatenate(feats, 0).astype(np.float32)
        save = {"features": feats, "labels": labels, "gx": gx, "gy": gy, "patch": d["patch"]}
        if types is not None:
            save["type"] = types
        torch.save(save, out / f.name)
        processed += 1
        if processed % 500 == 0:
            print(f"[extract-swin] {processed} patches  ({time.time()-t0:.0f}s)", flush=True)
    print(f"[extract-swin] done {processed} patches -> {out} ({time.time()-t0:.0f}s)")
