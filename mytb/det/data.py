"""Build the TB detection dataset from front patches + manual bbox annotations."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from .preprocess import build_5channel


def bbox_of_geom(geom: dict):
    typ = geom.get("type")
    if typ == "Polygon":
        coords = [p for ring in geom["coordinates"] for p in ring]
    elif typ == "MultiPolygon":
        coords = [p for poly in geom["coordinates"] for ring in poly for p in ring]
    else:
        return None
    if not coords:
        return None
    xs = [float(v[0]) for v in coords]
    ys = [float(v[1]) for v in coords]
    return min(xs), min(ys), max(xs), max(ys)


def load_geojson_boxes(path: Path, class_label: str = "Tumor Bud") -> list:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("type") != "FeatureCollection":
        raise ValueError(f"Expected FeatureCollection: {path}")
    boxes = []
    for feature in data.get("features", []):
        props = feature.get("properties") or {}
        cat = props.get("classification") or {}
        label = cat.get("name", "") if isinstance(cat, dict) else str(cat)
        if label.casefold().strip() != class_label.casefold().strip():
            continue
        box = bbox_of_geom(feature.get("geometry") or {})
        if box and box[2] > box[0] and box[3] > box[1]:
            boxes.append(box)
    return boxes


def _clean(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float) and np.isnan(v):
        return ""
    s = str(v).strip()
    return "" if s.lower() == "nan" else s


def _resolve_image(row, patch_root: Path, slide: str, x: int, y: int) -> str:
    patch_root = Path(patch_root)
    val = _clean(getattr(row, "collected_patch_path", None))
    if val and Path(val).is_file():
        return val
    names = []
    patch_name = _clean(getattr(row, "patch_name", None))
    if patch_name:
        names.append(Path(patch_name).name)
    for name in names:
        for parent in (Path(patch_root) / slide, Path(patch_root)):
            p = parent / name
            if p.is_file():
                return str(p)
    for suffix in (".png", ".jpg", ".jpeg"):
        p = Path(patch_root) / slide / f"{slide}_x{x}_y{y}{suffix}"
        if p.is_file():
            return str(p)
    return ""


def build_records(cfg) -> tuple[list[dict], dict]:
    front_csv = Path(cfg.front_csv)
    if not front_csv.exists():
        raise FileNotFoundError(f"front_csv not found: {front_csv}")
    front = pd.read_csv(front_csv)
    required = {"slide_name", "x_level0", "y_level0", "patch_name"}
    if not required.issubset(front.columns):
        raise ValueError(f"front_csv missing columns: {required - set(front.columns)}")

    slides = sorted(front["slide_name"].astype(str).unique().tolist())
    rng = np.random.default_rng(int(cfg.seed))
    order = rng.permutation(len(slides))
    n = len(slides)
    n_train = round(n * float(cfg.train_frac))
    n_val = round(n * float(cfg.val_frac))
    split_of = {}
    for i, idx in enumerate(order):
        split = "train" if i < n_train else "val" if i < n_train + n_val else "test"
        split_of[slides[int(idx)]] = split

    split_csv = Path(cfg.split_csv)
    split_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(split_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["slide_id", "split"])
        for s in slides:
            w.writerow([s, split_of[s]])

    ann_root = Path(cfg.annotation_root)
    if not any(ann_root.glob("*.geojson")):
        raise FileNotFoundError(f"No annotation GeoJSON files found in {ann_root}")
    ann_cache: dict[str, list] = {}
    records = []
    skipped_no_image = 0
    patch_size = int(cfg.patch_size)
    for row in front.itertuples():
        slide = str(row.slide_name)
        x0 = int(float(row.x_level0))
        y0 = int(float(row.y_level0))
        if slide not in ann_cache:
            gf = ann_root / f"{slide}.geojson"
            if not gf.exists():
                ann_cache[slide] = []
            else:
                ann_cache[slide] = load_geojson_boxes(gf)
        local_boxes = []
        for (bx0, by0, bx1, by1) in ann_cache[slide]:
            if getattr(cfg, "gt_assignment", "inside") == "inside":
                if bx0 >= x0 and by0 >= y0 and bx1 <= x0 + patch_size and by1 <= y0 + patch_size:
                    local_boxes.append([float(bx0 - x0), float(by0 - y0), float(bx1 - bx0), float(by1 - by0)])
            else:
                cx = (bx0 + bx1) / 2.0
                cy = (by0 + by1) / 2.0
                if x0 <= cx < x0 + patch_size and y0 <= cy < y0 + patch_size:
                    lx0 = max(float(bx0), float(x0))
                    ly0 = max(float(by0), float(y0))
                    lx1 = min(float(bx1), float(x0 + patch_size))
                    ly1 = min(float(by1), float(y0 + patch_size))
                    orig = (bx1 - bx0) * (by1 - by0)
                    clip = (lx1 - lx0) * (ly1 - ly0)
                    if clip >= getattr(cfg, "gt_min_frac", 0.5) * orig:
                        local_boxes.append([lx0 - x0, ly0 - y0, lx1 - lx0, ly1 - ly0])
        image_path = _resolve_image(row, cfg.patch_root, slide, x0, y0)
        if not image_path:
            skipped_no_image += 1
            continue
        records.append({
            "slide_id": slide,
            "patch_name": str(row.patch_name),
            "image_path": image_path,
            "x0": x0,
            "y0": y0,
            "boxes": json.dumps(local_boxes),
            "n_boxes": len(local_boxes),
            "split": split_of[slide],
        })

    out_csv = Path(cfg.dataset_root) / "records.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(out_csv, index=False)
    write_coco(records, cfg.dataset_root, patch_size)
    print(f"Records: {len(records)} patches across {n} slides -> {out_csv}")
    if skipped_no_image:
        print(f"Skipped {skipped_no_image} front rows with no resolvable image (e.g. not collected).")
    return records, split_of


def write_coco(records: list[dict], out_dir, patch_size: int) -> Path:
    out = Path(out_dir)
    ann_dir = out / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        (out / f"{split}2017").mkdir(parents=True, exist_ok=True)
    categories = [{"id": 1, "name": "TB"}]
    for split in ("train", "val", "test"):
        recs = [r for r in records if r["split"] == split]
        images, annotations = [], []
        ann_id = 1
        for img_id, r in enumerate(recs, 1):
            images.append({
                "id": img_id,
                "file_name": r["image_path"],
                "width": int(patch_size),
                "height": int(patch_size),
            })
            for b in json.loads(r["boxes"]):
                x, y, w, h = b
                annotations.append({
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": 1,
                    "bbox": [float(x), float(y), float(w), float(h)],
                    "area": float(w) * float(h),
                    "iscrowd": 0,
                })
                ann_id += 1
        payload = {"images": images, "annotations": annotations, "categories": categories}
        with open(ann_dir / f"instances_{split}2017.json", "w", encoding="utf-8") as f:
            json.dump(payload, f)
    return ann_dir


class DetDataset(Dataset):
    def __init__(self, records: list[dict], split: str, img_size: int = 512, positive_only: bool = True):
        self.records = [r for r in records if r["split"] == split]
        if positive_only:
            self.records = [r for r in self.records if r["n_boxes"] > 0]
        self.img_size = int(img_size)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        img = Image.open(rec["image_path"]).convert("RGB").resize((self.img_size, self.img_size))
        x5 = build_5channel(np.asarray(img))
        image = torch.from_numpy(x5).permute(2, 0, 1).contiguous()
        boxes = json.loads(rec["boxes"])
        target = {
            "boxes": torch.as_tensor([[b[0], b[1], b[0] + b[2], b[1] + b[3]] for b in boxes], dtype=torch.float32),
            "labels": torch.ones((len(boxes),), dtype=torch.int64),
            "slide_id": rec["slide_id"],
            "x0": rec["x0"],
            "y0": rec["y0"],
        }
        return image, target
