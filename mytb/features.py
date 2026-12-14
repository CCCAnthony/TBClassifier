"""Frozen UNI feature extraction over tiled 512px level-0 patches.

The encoder itself is reused from the original ``uni`` package via a
configurable path; nothing about the UNI architecture or transform changes.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .config import load_config, path_of


def _import_uni(cfg: dict):
    from .uni import get_encoder
    from .uni.downstream.extract_patch_features import extract_patch_features_with_coords_from_dataloader

    return get_encoder, extract_patch_features_with_coords_from_dataloader


class WSIPatchDataset(Dataset):
    def __init__(self, patch_dir: Path, transform):
        self.patch_dir = Path(patch_dir)
        self.transform = transform
        self.patch_paths = sorted(self.patch_dir.glob("*.png"))
        if not self.patch_paths:
            raise RuntimeError(f"No PNG patches found in: {self.patch_dir}")

    def __len__(self):
        return len(self.patch_paths)

    def __getitem__(self, index: int):
        patch_path = self.patch_paths[index]
        image = Image.open(patch_path).convert("RGB")
        image = self.transform(image)
        match = re.search(r"_x(\d+)_y(\d+)$", patch_path.stem)
        if match is None:
            raise ValueError(f"Cannot parse coordinates from: {patch_path.name}")
        return image, int(match.group(1)), int(match.group(2)), patch_path.name


def load_slide_meta(slide_dir: Path) -> dict:
    meta_path = slide_dir / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"{slide_dir} has no meta.json; run the tile step first so per-slide MPP is recorded."
        )
    return json.loads(meta_path.read_text(encoding="utf-8"))


def process_one_slide(slide_dir: Path, model, transform, device, feature_root: Path, feats: dict) -> None:
    slide_name = slide_dir.name
    meta = load_slide_meta(slide_dir)
    dataset = WSIPatchDataset(slide_dir, transform)
    loader = DataLoader(
        dataset,
        batch_size=int(feats["batch_size"]),
        shuffle=False,
        num_workers=int(feats["num_workers"]),
        pin_memory=True,
    )

    extract_fn = feats["extract_fn"]
    asset = extract_fn(model=model, dataloader=loader)
    embeddings = asset["embeddings"]
    coords = asset["coords"]
    patch_names = asset["patch_names"]

    feature_root.mkdir(parents=True, exist_ok=True)
    out_path = feature_root / f"{slide_name}_UNI_features.pt"
    torch.save(
        {
            "slide_name": slide_name,
            "encoder": "UNI",
            "embeddings": torch.from_numpy(embeddings),
            "coords": torch.from_numpy(coords),
            "patch_names": patch_names,
            "mpp_x": float(meta["mpp_x"]),
            "mpp_y": float(meta["mpp_y"]),
        },
        out_path,
    )
    print(f"{slide_name}: embeddings={embeddings.shape} -> {out_path.name}", flush=True)


def run_features(cfg: dict, only_case: str | None = None) -> Path:
    patch_root = path_of(cfg, "patch_root")
    feature_root = path_of(cfg, "feature_root")
    if not patch_root.is_dir():
        raise FileNotFoundError(f"patch_root not found: {patch_root}")
    feature_root.mkdir(parents=True, exist_ok=True)

    feats = cfg["features"]
    device = torch.device("cuda" if torch.cuda.is_available() and str(feats.get("device", "cuda")).startswith("cuda") else "cpu")
    print(f"Device: {device}", flush=True)

    get_encoder, extract_fn = _import_uni(cfg)
    assets_dir = path_of(cfg, "uni_assets_root")
    model, transform = get_encoder(
        enc_name=str(feats.get("encoder", "uni")),
        img_resize=int(feats.get("img_resize", 224)),
        center_crop=bool(feats.get("center_crop", True)),
        device=device,
        assets_dir=str(assets_dir),
    )
    model.eval()

    slide_dirs = sorted([p for p in patch_root.iterdir() if p.is_dir()])
    if only_case is not None:
        slide_dirs = [p for p in slide_dirs if p.name == str(only_case)]
    print(f"Found {len(slide_dirs)} WSI folders.", flush=True)

    ctx = {"extract_fn": extract_fn}
    for slide_dir in slide_dirs:
        try:
            process_one_slide(slide_dir, model, transform, device, feature_root, {**feats, **ctx})
        except Exception as e:
            print(f"Slide FAILED: {slide_dir.name}: {e}", flush=True)
            continue

    print(f"Features written to: {feature_root}")
    return feature_root
