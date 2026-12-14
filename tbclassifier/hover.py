"""HoVer-Net mask-level nucleus inference + example-mask visualization."""
from __future__ import annotations

from .data import read_records

import sys
from pathlib import Path

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HOOVER_ROOT = PROJECT_ROOT / "hover_net-master"
DEFAULT_WEIGHTS = PROJECT_ROOT / "weights" / "hovernet_fast_pannuke_type_tf2pytorch.tar"
OUT_SIZE = 164
IN_SIZE = 256
SCALE = IN_SIZE / OUT_SIZE


def load_hovernet(weights=None, device="cuda", nr_types=6, mode="fast", root=None):
    weights = weights or DEFAULT_WEIGHTS
    root = Path(root or HOOVER_ROOT).resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from models.hovernet.net_desc import create_model

    net = create_model(input_ch=3, nr_types=nr_types, freeze=True, mode=mode)
    state = torch.load(str(weights), map_location="cpu", weights_only=False)["desc"]
    if all(k.split(".")[0] == "module" for k in state.keys()):
        state = {".".join(k.split(".")[1:]): v for k, v in state.items()}
    net.load_state_dict(state, strict=True)
    net = torch.nn.DataParallel(net).to(device)
    net.eval()
    return net


def infer_nuclei_masks(net, img_rgb, device="cuda", nr_types=6):
    """Return (nuclei_list, inst_map) where inst_map is the 164x164 instance map."""
    from models.hovernet.post_proc import process
    from models.hovernet.run_desc import infer_step

    x = torch.from_numpy(np.ascontiguousarray(img_rgb)).unsqueeze(0).to(device)
    pred = infer_step(x, net)
    inst_map, inst_info = process(pred[0], nr_types=nr_types, return_centroids=True)
    nuclei = []
    for inst_id, info in (inst_info or {}).items():
        (rmin, cmin), (rmax, cmax) = info["bbox"]
        nuclei.append({
            "id": int(inst_id),
            "cx": float(info["centroid"][0]) * SCALE,
            "cy": float(info["centroid"][1]) * SCALE,
            "w": float(cmax - cmin) * SCALE,
            "h": float(rmax - rmin) * SCALE,
            "type": int(info["type"]),
        })
    return nuclei, inst_map


def nucleus_region(inst_map, inst_id, dilate_radius=24, region_max=128):
    """Dilate one nucleus mask -> region bbox (<= region_max) in 256-space."""
    m = (inst_map == inst_id).astype(np.uint8)
    r164 = max(1, int(dilate_radius / SCALE))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r164 + 1, 2 * r164 + 1))
    dm = cv2.dilate(m, kernel)
    ys, xs = np.where(dm > 0)
    if len(xs) == 0:
        return None, m, dm
    cx = (xs.min() + xs.max() + 1) / 2.0 * SCALE
    cy = (ys.min() + ys.max() + 1) / 2.0 * SCALE
    half = region_max / 2.0
    bx0 = max(0, int(cx - half)); by0 = max(0, int(cy - half))
    bx1 = min(256, bx0 + region_max); by1 = min(256, by0 + region_max)
    bx0 = max(0, bx1 - region_max); by0 = max(0, by1 - region_max)
    return (bx0, by0, bx1, by1), m, dm


def run_mask_examples(config, n_examples=200, split="val"):
    """Save n_examples nucleus (mask / dilated / region) figures."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from PIL import Image

    from .data import subpatch_offsets

    net = load_hovernet(device="cuda", root=config["hovernet"]["root"], weights=config["hovernet"]["weights"])
    df = read_records(config)
    df = df[df["split"] == split]
    out_dir = Path(config["out"]["root"]) / "mask_examples"
    out_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    for _, rec in df.iterrows():
        if saved >= n_examples:
            break
        img = np.asarray(Image.open(rec["image_path"]).convert("RGB"))
        for sy, sx in subpatch_offsets(int(config["data"]["sub_size"]), int(config["data"]["stride"])):
            if saved >= n_examples:
                break
            crop = img[sy:sy + 256, sx:sx + 256]
            nuclei, inst_map = infer_nuclei_masks(net, crop)
            for nuc in nuclei:
                if saved >= n_examples:
                    break
                box, m164, dm164 = nucleus_region(
                    inst_map, nuc["id"],
                    dilate_radius=int(config["data"]["dilate_radius"]),
                    region_max=int(config["data"]["region_max"]))
                if box is None:
                    continue
                bx0, by0, bx1, by1 = box
                # upscale masks to 256 for overlay
                m = cv2.resize(m164, (256, 256), interpolation=cv2.INTER_NEAREST)
                dm = cv2.resize(dm164, (256, 256), interpolation=cv2.INTER_NEAREST)
                fig, axes = plt.subplots(1, 3, figsize=(12, 4))
                axes[0].imshow(crop)
                axes[0].imshow(np.ma.masked_where(m == 0, m), cmap="Reds", alpha=0.6)
                axes[0].set_title(f"nucleus mask (type={nuc['type']})")
                axes[1].imshow(crop)
                axes[1].imshow(np.ma.masked_where(dm == 0, dm), cmap="Blues", alpha=0.6)
                axes[1].set_title("dilated mask")
                axes[2].imshow(crop[by0:by1, bx0:bx1])
                axes[2].set_title(f"region {bx1-bx0}x{by1-by0}")
                for ax in axes:
                    ax.axis("off")
                fig.suptitle(f"patch={rec['patch_name']}  nucleus_id={nuc['id']}  "
                             f"cx={nuc['cx']:.0f} cy={nuc['cy']:.0f} type={nuc['type']}")
                fig.tight_layout()
                fig.savefig(out_dir / f"mask_{saved:03d}.png", dpi=110)
                plt.close(fig)
                saved += 1
    print(f"[mask_examples] saved {saved} examples -> {out_dir}")
    return out_dir
