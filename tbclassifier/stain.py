"""Self-contained Macenko + H/E deconvolution -> 4-channel [R,G,B,H] tensor."""
from __future__ import annotations

import numpy as np
import torch
from skimage.color import rgb2hed

RGBH_MEAN = [0.485, 0.456, 0.406, 0.5]
RGBH_STD = [0.229, 0.224, 0.225, 0.5]


def macenko_normalize(rgb: np.ndarray, Io: int = 240, alpha: float = 1.0, beta: float = 0.15) -> np.ndarray:
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected [H,W,3] uint8 RGB, got {rgb.shape}")
    od = -np.log((rgb.astype(np.float64) + 1.0) / Io)
    shape = od.shape
    od_flat = od.reshape(-1, 3)
    valid = (od_flat > beta).any(axis=1)
    if valid.sum() < 2:
        return rgb
    od_hat = od_flat[valid]
    _, _, vt = np.linalg.svd(od_hat, full_matrices=False)
    proj = od_hat @ vt[:2].T
    phi = np.arctan2(proj[:, 1], proj[:, 0])
    min_phi = np.percentile(phi, alpha)
    max_phi = np.percentile(phi, 100 - alpha)
    v_min = vt[0] * np.cos(min_phi) + vt[1] * np.sin(min_phi)
    v_max = vt[0] * np.cos(max_phi) + vt[1] * np.sin(max_phi)
    if v_min[0] > v_max[0]:
        v_min, v_max = v_max, v_min
    he = np.stack([v_min, v_max], axis=1)
    concentrations = np.linalg.lstsq(he, od_flat.T, rcond=None)[0]
    max_c = np.percentile(concentrations, 99, axis=1, keepdims=True)
    concentrations = concentrations / (max_c + 1e-6)
    od_norm = he @ concentrations
    rgb_norm = Io * np.exp(-od_norm.T.reshape(shape)) - 1.0
    return np.clip(rgb_norm, 0, 255).astype(np.uint8)


def build_4channel(rgb: np.ndarray, h_od_max: float = 0.15) -> np.ndarray:
    """Return float32 [H,W,4]=[R,G,B,H] with RGB in [0,1] and H optical density in [0,1]."""
    rgb_norm = macenko_normalize(rgb)
    hed = rgb2hed(rgb_norm)
    h = np.clip(hed[..., 0], 0, h_od_max) / h_od_max
    rgb01 = rgb_norm.astype(np.float32) / 255.0
    return np.concatenate([rgb01, h[..., None].astype(np.float32)], axis=-1).astype(np.float32)


def to_tensor(rgb: np.ndarray) -> torch.Tensor:
    x = build_4channel(rgb)
    return normalize_4channel(x)


def normalize_4channel(x4: np.ndarray) -> torch.Tensor:
    """[H, W, 4] float32 -> [4, H, W] mean/std-normalized tensor."""
    t = torch.from_numpy(x4).permute(2, 0, 1).contiguous()
    mean = torch.tensor(RGBH_MEAN).view(4, 1, 1)
    std = torch.tensor(RGBH_STD).view(4, 1, 1)
    return (t - mean) / std
