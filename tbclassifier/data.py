"""Data helpers: sub-patch offsets + nucleus (budding vs non-budding) labels."""
from __future__ import annotations

import json
from pathlib import Path, PureWindowsPath
import pandas as pd


def subpatch_offsets(sub_size, stride, patch_size=512):
    return [(sy, sx) for sy in range(0, patch_size - sub_size + 1, stride)
            for sx in range(0, patch_size - sub_size + 1, stride)]


def patch_boxes(config):
    """Return {patch_name: [[x,y,w,h], ...]} from records.csv (patch-local coords)."""
    df = pd.read_csv(config["data"]["records_csv"])
    return {str(r["patch_name"]): json.loads(r["boxes"]) for _, r in df.iterrows()}


def nucleus_label(gx, gy, boxes):
    """1 if the nucleus center (patch-local 512 coords) falls inside any manual TB bbox."""
    return 1 if any(x <= gx < x + w and y <= gy < y + h for (x, y, w, h) in boxes) else 0


def read_records(config):
    """Resolve a records.csv image path against the manifest and configured patch root."""
    csv = Path(config["data"]["records_csv"])
    df = pd.read_csv(csv, dtype={"patch_name": str, "slide_id": str})
    root = Path(config["data"]["patch_root"])
    def resolve(row):
        raw = str(row["image_path"])
        name = PureWindowsPath(raw.replace("/", "\\")).name
        candidates = [Path(raw), csv.parent / raw, root / str(row["slide_id"]) / name, root / name,
                      root / str(row["slide_id"]) / str(row["patch_name"]), root / str(row["patch_name"])]
        return str(next((v.resolve() for v in candidates if v.is_file()), candidates[2]))
    df["image_path"] = df.apply(resolve, axis=1)
    return df
