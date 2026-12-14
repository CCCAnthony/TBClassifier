"""Resume-safe SVS -> level-0 PNG patch extraction with per-slide MPP.

Method unchanged from the original ``svs2patch_resume.py``; the only additions
are per-slide MPP capture and a manifest, so downstream stages never hard-code
micrometre-per-pixel values.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import cv2
import numpy as np
import openslide
from PIL import Image

from .config import load_config, path_of


def get_tissue_ratio(rgb_patch: np.ndarray, saturation_threshold: int, value_threshold: int) -> float:
    hsv = cv2.cvtColor(rgb_patch, cv2.COLOR_RGB2HSV)
    mask = (hsv[:, :, 1] > saturation_threshold) & (hsv[:, :, 2] < value_threshold)
    return float(np.mean(mask))


def read_mpp(slide: openslide.OpenSlide) -> tuple[float, float]:
    x = slide.properties.get("openslide.mpp-x")
    y = slide.properties.get("openslide.mpp-y")
    if x is None or y is None:
        raise ValueError("SVS is missing openslide.mpp-x/y; refusing to tile without per-slide MPP")
    return float(x), float(y)


def valid_existing(path: Path, verify: bool) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    if not verify:
        return True
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except (OSError, ValueError, SyntaxError):
        return False


def atomic_save_png(image: Image.Image, destination: Path) -> None:
    temp = destination.with_name(destination.name + ".part")
    try:
        if temp.exists():
            temp.unlink()
        image.save(temp, format="PNG")
        with Image.open(temp) as check:
            check.verify()
        os.replace(temp, destination)
    finally:
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass
def process_wsi(svs_path: Path, patch_root: Path, tiling: dict) -> dict:
    patch_size = int(tiling["patch_size"])
    stride = int(tiling["stride"])
    slide_name = svs_path.stem
    slide_dir = patch_root / slide_name
    slide_dir.mkdir(parents=True, exist_ok=True)

    counters = {"saved": 0, "existing": 0, "background": 0, "read_errors": 0, "save_errors": 0}
    slide = openslide.OpenSlide(str(svs_path))
    try:
        mpp_x, mpp_y = read_mpp(slide)
        width, height = slide.dimensions
        for y in range(0, height - patch_size + 1, stride):
            for x in range(0, width - patch_size + 1, stride):
                destination = slide_dir / f"{slide_name}_x{x}_y{y}.png"
                if valid_existing(destination, bool(tiling.get("verify_existing", False))):
                    counters["existing"] += 1
                    continue

                try:
                    patch = slide.read_region((x, y), 0, (patch_size, patch_size)).convert("RGB")
                except (openslide.OpenSlideError, OSError):
                    counters["read_errors"] += 1
                    try:
                        slide.close()
                        slide = openslide.OpenSlide(str(svs_path))
                    except (openslide.OpenSlideError, OSError) as reopen_error:
                        raise RuntimeError(f"Cannot reopen {svs_path}: {reopen_error}") from reopen_error
                    continue

                if get_tissue_ratio(
                    np.asarray(patch),
                    int(tiling["saturation_threshold"]),
                    int(tiling["value_threshold"]),
                ) < float(tiling["min_tissue_ratio"]):
                    counters["background"] += 1
                    continue

                try:
                    atomic_save_png(patch, destination)
                    counters["saved"] += 1
                except (OSError, ValueError):
                    counters["save_errors"] += 1

        meta = {
            "slide_name": slide_name,
            "mpp_x": mpp_x,
            "mpp_y": mpp_y,
            "width": width,
            "height": height,
            "patch_size": patch_size,
            "stride": stride,
            "n_patches": len(list(slide_dir.glob("*.png"))),
        }
        (slide_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"{slide_name}: mpp=({mpp_x},{mpp_y}) size={width}x{height} | " + " ".join(f"{k}={v}" for k, v in counters.items()), flush=True)
        return meta
    finally:
        slide.close()


def write_manifest(patch_root: Path) -> Path:
    import csv

    rows = []
    for slide_dir in sorted([p for p in patch_root.iterdir() if p.is_dir()]):
        meta_path = slide_dir / "meta.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        rows.append({
            "slide_name": meta["slide_name"],
            "mpp_x": meta["mpp_x"],
            "mpp_y": meta["mpp_y"],
            "width": meta["width"],
            "height": meta["height"],
            "patch_size": meta["patch_size"],
            "stride": meta["stride"],
            "n_patches": meta["n_patches"],
        })

    manifest = patch_root / "manifest.csv"
    fieldnames = ["slide_name", "mpp_x", "mpp_y", "width", "height", "patch_size", "stride", "n_patches"]
    with open(manifest, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return manifest


def run_tiling(cfg: dict, only_case: str | None = None) -> Path:
    svs_root = path_of(cfg, "svs_root")
    patch_root = path_of(cfg, "patch_root")
    if not svs_root.is_dir():
        raise FileNotFoundError(f"svs_root not found: {svs_root}")
    patch_root.mkdir(parents=True, exist_ok=True)

    usage = shutil.disk_usage(patch_root)
    free_gib = usage.free / (1024 ** 3)
    print(f"Output filesystem free space: {free_gib:.1f} GiB", flush=True)

    slides = sorted(p for p in svs_root.iterdir() if p.is_file() and p.suffix.lower() == ".svs")
    if only_case is not None:
        slides = [p for p in slides if p.stem == str(only_case)]
    print(f"Found {len(slides)} SVS files to process.", flush=True)

    for svs_path in slides:
        try:
            process_wsi(svs_path, patch_root, cfg["tiling"])
        except Exception as e:
            print(f"Slide FAILED: {svs_path.name}: {e}", flush=True)
            continue

    manifest = write_manifest(patch_root)
    print(f"Manifest: {manifest}")
    return manifest
