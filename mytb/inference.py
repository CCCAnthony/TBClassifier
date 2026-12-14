"""Apply a trained SCAN model.pt to (new) UNI features.

Ported from the original ``ssl/inference.py``; same post-processing and the
same four performance visualizations as the training path.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "16")
os.environ.setdefault("OMP_NUM_THREADS", "16")
os.environ.setdefault("MKL_NUM_THREADS", "16")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "16")

import numpy as np
import torch
import torch.nn.functional as F

from .ssl.data import load_uni_features
from .ssl.models import SCANHead
from .ssl.outputs import save_standard_outputs
from .ssl.utils import l2_normalize_np, resolve_device, seed_everything
from .ssl.visualization import make_four_visualizations


def _load_checkpoint(model_path: Path) -> dict:
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or not {"state_dict", "input_dim", "num_clusters"}.issubset(ckpt):
        raise ValueError(f"Invalid checkpoint: {model_path}")
    return ckpt


def predict_ssl_batched(x_np: np.ndarray, model, device, batch_size: int = 8192):
    probs_parts = []
    n = len(x_np)
    model.eval()
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            xb = torch.from_numpy(x_np[start:end]).to(device, non_blocking=True)
            probs = F.softmax(model(xb), dim=1)
            probs_parts.append(probs.detach().cpu().numpy().astype(np.float32))
    probs_np = np.concatenate(probs_parts, axis=0)
    labels = probs_np.argmax(axis=1).astype(np.int64)
    return labels, probs_np


def run_predict(cfg: dict, uni_path, model_path, tumor_cluster=None, output_dir=None) -> Path:
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"model.pt not found: {model_path}")
    ckpt = _load_checkpoint(model_path)

    seed_everything(int(cfg["clustering"]["seed"]))
    device = resolve_device(cfg["clustering"].get("device", "cuda"))
    dataset = load_uni_features(Path(uni_path))

    input_dim = int(ckpt["input_dim"])
    num_clusters = int(ckpt["num_clusters"])
    if dataset.dim != input_dim:
        raise ValueError(f"Feature dim mismatch: data={dataset.dim}, model={input_dim}")

    if tumor_cluster is None:
        semantic_map = model_path.parent / "semantic_map.json"
        if semantic_map.exists():
            tumor_cluster = json.loads(semantic_map.read_text(encoding="utf-8")).get("tumor_cluster")
    if tumor_cluster is None:
        tumor_cluster = cfg.get("semantic", {}).get("tumor_cluster")
    if tumor_cluster is not None and not (0 <= int(tumor_cluster) < num_clusters):
        raise ValueError(f"tumor_cluster={tumor_cluster} outside [0,{num_clusters-1}]")

    out_dir = Path(output_dir) if output_dir else model_path.parent / f"inference_{Path(uni_path).name}"
    out_dir.mkdir(parents=True, exist_ok=True)

    x_np = l2_normalize_np(dataset.features.astype(np.float32))
    model = SCANHead(input_dim, num_clusters).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    labels, probabilities = predict_ssl_batched(x_np, model, device)

    result = {
        "latent": x_np.astype(np.float32, copy=False),
        "labels": labels,
        "probabilities": probabilities,
        "history": [],
        "extra": {"mode": "inference", "model_path": str(model_path)},
    }
    vcfg = {
        "seed": int(cfg["clustering"]["seed"]),
        "tumor_cluster": tumor_cluster,
        "visualization": cfg.get("visualization", {}),
    }
    save_standard_outputs(dataset, result, vcfg, "scan", out_dir)
    make_four_visualizations(dataset, result["latent"], result["labels"], result["probabilities"], vcfg, out_dir)
    print(f"Predictions written to: {out_dir}")
    return out_dir
