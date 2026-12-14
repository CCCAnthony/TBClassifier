"""Training entrypoint for the vendored Deformable-DETR (Swin-T or UNI+ViT-Adapter, 4-channel [R,G,B,H]).

Uses the pure-PyTorch MSDeformAttn fallback, so no CUDA op compilation is needed
on Windows. Run from ``mytb/det/detr_deformable``.
"""
from __future__ import annotations

from pathlib import Path

import sys

from .config import DetConfig


def run_training(cfg: DetConfig, swin_pretrained_path: str | None = None):
    detr_dir = Path(__file__).resolve().parent / "detr_deformable"
    is_uni = str(cfg.backbone) == "uni_adapter"
    out_dir = Path(cfg.dataset_root).parent / "detr_runs" / ("deform_uni4ch" if is_uni else "deform_swin4ch")
    cmd = [
        sys.executable, "main.py",
        "--backbone", cfg.backbone,
        "--in_channels", str(cfg.in_channels),
        "--img_size", str(cfg.patch_size),
        "--num_classes", "2",
        "--num_queries", str(cfg.num_queries),
        "--nheads", str(cfg.nheads),
        "--enc_layers", str(cfg.enc_layers),
        "--dec_layers", str(cfg.dec_layers),
        "--num_feature_levels", "4",
        "--coco_path", cfg.dataset_root,
        "--epochs", "300",
        "--lr", "2e-4",
        "--lr_backbone", "2e-5",
        "--lr_drop", "200",
        "--batch_size", "4",
        "--print_freq", "100000",
        "--output_dir", str(out_dir),
    ]
    if cfg.two_stage:
        cmd += ["--two_stage", "--with_box_refine"]
    if is_uni:
        cmd += ["--uni_ckpt", cfg.uni_ckpt, "--uni_train_mode", cfg.uni_train_mode]
    elif swin_pretrained_path:
        cmd += ["--swin_pretrained_path", swin_pretrained_path]
    if cfg.prototype_path:
        cmd += ["--prototype_path", cfg.prototype_path]
    print("Run the vendored Deformable-DETR training from this directory:")
    print(f"  cd {detr_dir}")
    print("  " + " ".join(cmd))
    print("Prerequisites: pip install pycocotools timm scikit-image safetensors; CUDA GPU required.")
