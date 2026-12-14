from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

import numpy as np
import torch


@dataclass
class UNIDataset:
    features: np.ndarray          # [N, D], float32
    coords: np.ndarray            # [N, 2], int64/float32
    slide_names: np.ndarray       # [N], object/str
    patch_names: np.ndarray       # [N], object/str
    source_files: List[str]

    @property
    def n(self) -> int:
        return int(self.features.shape[0])

    @property
    def dim(self) -> int:
        return int(self.features.shape[1])


def _to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _pick_key(d: dict, keys: Sequence[str]):
    for k in keys:
        if k in d:
            return d[k], k
    return None, None


def _load_one_pt(path: Path):
    try:
        obj = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        obj = torch.load(path, map_location="cpu")
    if not isinstance(obj, dict):
        raise ValueError(f"{path} is not a dict-like UNI feature file")

    feat, feat_key = _pick_key(obj, ["embeddings", "features", "feature", "feats"])
    coords, coord_key = _pick_key(obj, ["coords", "coords_level0", "coordinates", "xy"])

    if feat is None or coords is None:
        raise ValueError(
            f"{path} does not contain compatible feature/coordinate keys. "
            f"Expected feature key in embeddings/features and coordinate key in coords/coords_level0."
        )

    feat = _to_numpy(feat).astype(np.float32)
    coords = _to_numpy(coords)

    if feat.ndim != 2:
        raise ValueError(f"{path}: {feat_key} must be 2D [N,D], got {feat.shape}")
    if coords.ndim != 2 or coords.shape[1] < 2:
        raise ValueError(f"{path}: {coord_key} must be [N,2+], got {coords.shape}")
    coords = coords[:, :2]
    if len(feat) != len(coords):
        raise ValueError(f"{path}: feature rows {len(feat)} != coord rows {len(coords)}")

    slide_name = obj.get("slide_name", path.stem.replace("_UNI_features", ""))
    slide_names = np.asarray([str(slide_name)] * len(feat), dtype=object)

    names, _ = _pick_key(obj, ["patch_names", "names", "filenames"])
    if names is None:
        names = [f"{slide_name}_patch_{i:07d}" for i in range(len(feat))]
    names = np.asarray(list(names), dtype=object)
    if len(names) != len(feat):
        raise ValueError(f"{path}: patch_names length {len(names)} != feature rows {len(feat)}")

    return feat, coords, slide_names, names


def load_uni_features(uni_path: str | Path) -> UNIDataset:
    """
    Load either a single .pt feature file or a directory of per-slide .pt files.

    Compatible keys:
      embeddings/features : [N,D]
      coords/coords_level0: [N,2]
      slide_name          : optional
      patch_names         : optional
    """
    uni_path = Path(uni_path)
    if not uni_path.exists():
        raise FileNotFoundError(f"UNI path does not exist: {uni_path}")

    if uni_path.is_file():
        paths = [uni_path]
    else:
        paths = sorted(uni_path.rglob("*.pt"))

    if not paths:
        raise FileNotFoundError(f"No .pt files found under: {uni_path}")

    feats, coords, slides, names, used = [], [], [], [], []
    errors = []
    for p in paths:
        try:
            f, c, s, n = _load_one_pt(p)
        except Exception as e:
            errors.append(f"{p}: {e}")
            continue
        feats.append(f)
        coords.append(c)
        slides.append(s)
        names.append(n)
        used.append(str(p))

    if not feats:
        msg = "\n".join(errors[:20])
        raise RuntimeError(f"No compatible UNI feature files were loaded.\n{msg}")

    dim_set = {x.shape[1] for x in feats}
    if len(dim_set) != 1:
        raise ValueError(f"Mixed UNI feature dimensions found: {sorted(dim_set)}")

    ds = UNIDataset(
        features=np.concatenate(feats, axis=0).astype(np.float32),
        coords=np.concatenate(coords, axis=0),
        slide_names=np.concatenate(slides, axis=0),
        patch_names=np.concatenate(names, axis=0),
        source_files=used,
    )

    if errors:
        print(f"[load_uni_features] Skipped {len(errors)} incompatible .pt files.")
    print(f"[load_uni_features] Loaded {ds.n} patches, dim={ds.dim}, slides={len(np.unique(ds.slide_names))}")
    return ds
