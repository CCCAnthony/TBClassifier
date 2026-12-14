"""Nucleus-region feature extraction (frozen UNI) + budding labels, resumable."""
from __future__ import annotations

from .data import read_records

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from .data import nucleus_label, patch_boxes, subpatch_offsets
from .hover import infer_nuclei_masks, load_hovernet, nucleus_region
from .model import FeatureExtractor
from .stain import build_4channel, normalize_4channel


def run_extract(config, metadata_only=False):
    device = "cuda"
    net = load_hovernet(device=device, root=config["hovernet"]["root"], weights=config["hovernet"]["weights"])
    model = None if metadata_only else FeatureExtractor(config).to(device)
    df = read_records(config)
    boxes_map = patch_boxes(config)
    offsets = subpatch_offsets(int(config["data"]["sub_size"]), int(config["data"]["stride"]))
    out = Path(config["out"]["root"])
    feat_dir = Path(config["data"]["source_feature_dir" if metadata_only else "feature_dir"])
    feat_dir.mkdir(parents=True, exist_ok=True)

    done = set(p.stem for p in feat_dir.glob("*.pt"))
    records = [r for _, r in df.iterrows() if str(r["patch_name"]) not in done]
    print(f"patches total={len(df)}  remaining={len(records)}")

    for ri, rec in enumerate(records):
        name = str(rec["patch_name"])
        img = np.asarray(Image.open(rec["image_path"]).convert("RGB"))
        arr4 = build_4channel(img)  # [512,512,4]
        boxes = boxes_map.get(name, [])
        feats, labels, gxs, gys, types = [], [], [], [], []
        seen = set()
        for sy, sx in offsets:
            crop_rgb = img[sy:sy + 256, sx:sx + 256]
            nuclei, inst_map = infer_nuclei_masks(net, crop_rgb)
            for nuc in nuclei:
                gx = sx + nuc["cx"]
                gy = sy + nuc["cy"]
                key = (round(gx / 4), round(gy / 4))  # dedup overlapping sub-patches
                if key in seen:
                    continue
                seen.add(key)
                box, _, _ = nucleus_region(
                    inst_map, nuc["id"],
                    dilate_radius=int(config["data"]["dilate_radius"]),
                    region_max=int(config["data"]["region_max"]))
                if box is None:
                    continue
                bx0, by0, bx1, by1 = box
                region = arr4[sy + by0:sy + by1, sx + bx0:sx + bx1]
                if region.shape[0] < 8 or region.shape[1] < 8:
                    continue
                if not metadata_only:
                    x = normalize_4channel(region).unsqueeze(0).to(device)
                    x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
                    f = model(x)
                    feats.append(f.cpu().numpy()[0])
                labels.append(nucleus_label(gx, gy, boxes))
                gxs.append(float(gx)); gys.append(float(gy)); types.append(int(nuc["type"]))
        if not labels:
            torch.save({"n": 0}, feat_dir / f"{name}.pt")
        else:
            torch.save({
                **({"features": np.stack(feats).astype(np.float32)} if not metadata_only else {}),
                "labels": np.array(labels, dtype=np.int64),
                "gx": np.array(gxs, dtype=np.float32),
                "gy": np.array(gys, dtype=np.float32),
                "type": np.array(types, dtype=np.int64),
                "patch": name,
            }, feat_dir / f"{name}.pt")
        if (ri + 1) % 100 == 0:
            print(f"[extract] {ri + 1}/{len(records)} patches", flush=True)
    print(f"[extract] done -> {feat_dir}")
    return feat_dir
