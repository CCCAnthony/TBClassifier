"""Post-hoc cluster -> tumor semantic mapping (never hard-coded in training)."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd


def _visualize(method_dir: Path, tumor_cluster: int, viz_cfg: dict) -> None:
    npz_path = method_dir / "latent_and_clusters.npz"
    if not npz_path.exists():
        print(f"[remap] {npz_path} not found; skip visualization.")
        return
    from .ssl.visualization import make_four_visualizations

    npz = np.load(npz_path, allow_pickle=True, mmap_mode="r")
    dataset = SimpleNamespace(
        coords=npz["coords"],
        slide_names=npz["slide_names"],
        patch_names=npz["patch_names"],
    )
    vcfg = {
        "seed": int(viz_cfg.get("seed", 42)),
        "tumor_cluster": int(tumor_cluster),
        "visualization": dict(viz_cfg),
    }
    vcfg["visualization"]["plot_spatial"] = True
    vcfg["visualization"]["plot_confidence"] = True
    vcfg["visualization"]["plot_umap"] = False
    vcfg["visualization"]["plot_tsne"] = False
    make_four_visualizations(dataset, npz["latent"], npz["labels"], npz["probabilities"], vcfg, method_dir)
    print(f"[remap] Visualizations written under {method_dir / 'visualizations'}")


def run_remap(method_dir: str | Path, tumor_cluster: int, viz_cfg: dict | None = None) -> Path:
    method_dir = Path(method_dir)
    src = method_dir / "assignments.csv"
    if not src.exists():
        raise FileNotFoundError(f"assignments.csv not found under: {method_dir}")

    df = pd.read_csv(src)
    if "cluster_id" not in df.columns:
        raise ValueError("assignments.csv is missing the cluster_id column")

    cluster_ids = sorted(pd.unique(df["cluster_id"].astype(int)).tolist())
    tumor_cluster = int(tumor_cluster)
    if tumor_cluster not in cluster_ids:
        raise ValueError(f"tumor_cluster={tumor_cluster} not in {cluster_ids}")

    prob_col = f"cluster_{tumor_cluster}_probability"
    if prob_col not in df.columns:
        raise ValueError(f"missing probability column: {prob_col}")

    df["tumor_probability"] = df[prob_col].astype(float)
    df["predicted_tumor"] = (df["cluster_id"].astype(int) == tumor_cluster).astype(int)

    out = method_dir / "assignments_tumor_mapped.csv"
    df.to_csv(out, index=False)

    semantic = {
        "tumor_cluster": tumor_cluster,
        "non_tumor_cluster": [c for c in cluster_ids if c != tumor_cluster][0],
        "note": "Post-hoc semantic mapping assigned after representative-patch review; cluster IDs from SCAN are otherwise unsupervised.",
    }
    (method_dir / "semantic_map.json").write_text(json.dumps(semantic, indent=2), encoding="utf-8")
    print(f"Wrote {out}")
    print(f"Wrote semantic_map.json: {semantic}")
    if viz_cfg is not None:
        _visualize(method_dir, tumor_cluster, viz_cfg)
    return out
