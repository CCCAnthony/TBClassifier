"""Training-curve plots from the vendored DETR log.txt (json-lines)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_loss_curve(log_path, out_path) -> str:
    df = pd.read_json(log_path, lines=True)
    epochs = df["epoch"] if "epoch" in df.columns else df.index
    fig, ax = plt.subplots(figsize=(7, 5))
    if "train_loss" in df.columns:
        ax.plot(epochs, df["train_loss"], label="train loss")
    if "test_loss" in df.columns:
        ax.plot(epochs, df["test_loss"], label="val loss")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return str(out_path)


def plot_mAP_curve(log_path, out_path) -> str:
    df = pd.read_json(log_path, lines=True)
    epochs = df["epoch"] if "epoch" in df.columns else df.index
    fig, ax = plt.subplots(figsize=(7, 5))
    if "test_coco_eval_bbox" in df.columns:
        mAP = df["test_coco_eval_bbox"].dropna().apply(lambda v: v[1] if isinstance(v, list) else v)
        ax.plot(epochs.iloc[mAP.index], mAP, label="val mAP")
    ax.set_xlabel("epoch")
    ax.set_ylabel("mAP")
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return str(out_path)
