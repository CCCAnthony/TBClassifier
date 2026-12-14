from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score


def save_standard_outputs(dataset, result: dict, cfg: dict, method: str, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    z = result["latent"].astype(np.float32)
    labels = result["labels"].astype(np.int64)
    probs = result["probabilities"].astype(np.float32)

    np.savez_compressed(
        out_dir / "latent_and_clusters.npz",
        latent=z,
        labels=labels,
        probabilities=probs,
        coords=dataset.coords,
        slide_names=dataset.slide_names.astype(str),
        patch_names=dataset.patch_names.astype(str),
    )

    df = pd.DataFrame({
        "global_index": np.arange(dataset.n),
        "slide_name": dataset.slide_names.astype(str),
        "patch_name": dataset.patch_names.astype(str),
        "x_level0": dataset.coords[:, 0],
        "y_level0": dataset.coords[:, 1],
        "cluster_id": labels,
        "confidence": probs.max(axis=1),
    })
    for c in range(probs.shape[1]):
        df[f"cluster_{c}_probability"] = probs[:, c]
    tumor_cluster = cfg.get("tumor_cluster", None)
    if tumor_cluster is not None:
        tc = int(tumor_cluster)
        df["tumor_probability"] = probs[:, tc]
        df["predicted_tumor"] = (labels == tc).astype(np.int64)
    df.to_csv(out_dir / "assignments.csv", index=False)

    # Representative rows nearest each cluster centroid in learned latent space.
    reps = []
    zn = z / np.clip(np.linalg.norm(z, axis=1, keepdims=True), 1e-12, None)
    for c in range(probs.shape[1]):
        idx = np.where(labels == c)[0]
        if len(idx) == 0:
            continue
        center = zn[idx].mean(axis=0)
        center /= max(np.linalg.norm(center), 1e-12)
        sim = zn[idx] @ center
        take = idx[np.argsort(-sim)[:min(30, len(idx))]]
        for rank, gi in enumerate(take, start=1):
            reps.append({
                "cluster_id": c,
                "rank": rank,
                "global_index": int(gi),
                "slide_name": str(dataset.slide_names[gi]),
                "patch_name": str(dataset.patch_names[gi]),
                "x_level0": float(dataset.coords[gi, 0]),
                "y_level0": float(dataset.coords[gi, 1]),
                "centroid_similarity": float(zn[gi] @ center),
            })
    pd.DataFrame(reps).to_csv(out_dir / "representative_patches.csv", index=False)

    if len(np.unique(labels)) > 1 and len(labels) > 10:
        rng = np.random.default_rng(int(cfg.get("seed", 42)))
        sample_n = min(10000, len(labels))
        si = rng.choice(len(labels), size=sample_n, replace=False)
        try:
            silhouette = float(silhouette_score(z[si], labels[si], metric="cosine"))
        except Exception:
            silhouette = None
    else:
        silhouette = None

    summary = {
        "method": method,
        "num_patches": dataset.n,
        "feature_dim": dataset.dim,
        "latent_dim": int(z.shape[1]),
        "num_clusters": int(probs.shape[1]),
        "cluster_counts": {str(c): int((labels == c).sum()) for c in range(probs.shape[1])},
        "tumor_cluster": tumor_cluster,
        "silhouette_cosine": silhouette,
        "source_files": dataset.source_files,
        "extra": result.get("extra", {}),
        "note": "Cluster IDs are unsupervised. A tumor/non-tumor semantic name is valid only after external/manual mapping.",
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    hist = result.get("history", [])
    if hist:
        pd.DataFrame({"epoch": np.arange(1, len(hist)+1), "loss": hist}).to_csv(out_dir / "training_history.csv", index=False)
