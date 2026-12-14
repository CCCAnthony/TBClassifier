from __future__ import annotations

from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


def _sample_indices(n: int, max_n: int, seed: int):
    if n <= max_n:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=max_n, replace=False))


def plot_umap(latent, labels, out_path: Path, max_points=15000, seed=42, point_size=8):
    idx = _sample_indices(len(latent), max_points, seed)
    x = latent[idx]
    y = labels[idx]
    try:
        import umap

        reducer = umap.UMAP(n_components=2, random_state=seed, metric="cosine")
        xy = reducer.fit_transform(x)
        name = "UMAP"
    except Exception as e:
        warnings.warn(f"UMAP unavailable ({e}); falling back to PCA.")
        xy = PCA(n_components=2, random_state=seed).fit_transform(x)
        name = "PCA fallback"

    plt.figure(figsize=(8, 7))
    plt.scatter(xy[:, 0], xy[:, 1], c=y, s=point_size, cmap="tab10", alpha=0.75)
    plt.xlabel(f"{name}-1")
    plt.ylabel(f"{name}-2")
    plt.title(f"{name} of learned patch representations")
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def plot_tsne(latent, labels, out_path: Path, max_points=5000, seed=42, point_size=8):
    idx = _sample_indices(len(latent), max_points, seed)
    x = latent[idx]
    y = labels[idx]
    if len(x) < 3:
        return
    perplexity = min(30, max(2, (len(x) - 1) // 3))
    xy = TSNE(n_components=2, random_state=seed, init="pca", learning_rate="auto", perplexity=perplexity).fit_transform(x)
    plt.figure(figsize=(8, 7))
    plt.scatter(xy[:, 0], xy[:, 1], c=y, s=point_size, cmap="tab10", alpha=0.75)
    plt.xlabel("t-SNE-1")
    plt.ylabel("t-SNE-2")
    plt.title("t-SNE of learned patch representations")
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def _spatial_plot(coords, values, out_path: Path, title: str, discrete: bool, point_size=18):
    plt.figure(figsize=(10, 8))
    if discrete:
        sc = plt.scatter(coords[:, 0], coords[:, 1], c=values, s=point_size, marker="s", cmap="tab10")
        cb = plt.colorbar(sc)
        cb.set_label("Cluster ID")
    else:
        sc = plt.scatter(coords[:, 0], coords[:, 1], c=values, s=point_size, marker="s", cmap="viridis", vmin=0.0, vmax=1.0)
        cb = plt.colorbar(sc)
        cb.set_label("Probability")
    plt.gca().invert_yaxis()
    plt.gca().set_aspect("equal", adjustable="box")
    plt.xlabel("WSI level-0 x")
    plt.ylabel("WSI level-0 y")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def make_four_visualizations(dataset, latent, labels, probabilities, cfg: dict, out_dir: Path):
    vis = cfg["visualization"]
    seed = int(cfg["seed"])
    tumor_cluster = cfg.get("tumor_cluster", None)
    vdir = out_dir / "visualizations"
    vdir.mkdir(parents=True, exist_ok=True)

    if vis.get("plot_umap", False):
        plot_umap(latent, labels, vdir / "01_umap.png", int(vis["max_points"]), seed, int(vis["point_size"]))

    if vis.get("plot_tsne", False):
        plot_tsne(latent, labels, vdir / "02_tsne.png", int(vis["tsne_max_points"]), seed, int(vis["point_size"]))

    slides = np.unique(dataset.slide_names)[: int(vis.get("max_slides", 50))]

    if vis.get("plot_spatial", False):
        cdir = vdir / "03_spatial_cluster_maps"
        cdir.mkdir(exist_ok=True)
        for slide in slides:
            idx = np.where(dataset.slide_names == slide)[0]
            coords = dataset.coords[idx]
            _spatial_plot(coords, labels[idx], cdir / f"{slide}.png", f"{slide}: spatial cluster map", True, int(vis["point_size"]))

    if vis.get("plot_confidence", False):
        pdir_name = "04_tumor_probability_maps" if tumor_cluster is not None else "04_cluster_confidence_maps"
        pdir = vdir / pdir_name
        pdir.mkdir(exist_ok=True)
        for slide in slides:
            idx = np.where(dataset.slide_names == slide)[0]
            coords = dataset.coords[idx]
            if tumor_cluster is None:
                vals = probabilities[idx].max(axis=1)
                title = f"{slide}: cluster confidence map"
            else:
                tc = int(tumor_cluster)
                if tc < 0 or tc >= probabilities.shape[1]:
                    raise ValueError(f"tumor_cluster={tc} is outside [0,{probabilities.shape[1]-1}]")
                vals = probabilities[idx, tc]
                title = f"{slide}: tumor probability (cluster {tc})"
            _spatial_plot(coords, vals, pdir / f"{slide}.png", title, False, int(vis["point_size"]))
