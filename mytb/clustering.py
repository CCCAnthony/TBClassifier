"""SCAN clustering over frozen UNI features (method unchanged)."""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "16")
os.environ.setdefault("OMP_NUM_THREADS", "16")
os.environ.setdefault("MKL_NUM_THREADS", "16")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "16")

from pathlib import Path

from .config import load_config, path_of
from .ssl.data import load_uni_features
from .ssl.methods import run_scan
from .ssl.outputs import save_standard_outputs
from .ssl.visualization import make_four_visualizations
from .ssl.utils import resolve_device, seed_everything


def run_clustering(cfg: dict, uni_path: str | None = None, method: str | None = None,
                   model_path: str | None = None) -> Path:
    cl = dict(cfg["clustering"])
    method = method or cl.get("method", "scan")
    if method != "scan":
        raise NotImplementedError("This project pins method=scan; only SCAN is supported.")

    uni_path = Path(uni_path) if uni_path else path_of(cfg, "feature_root")
    out_dir = path_of(cfg, "output_root") / method

    if model_path:
        from .inference import run_predict

        print(f"Reusing trained SCAN checkpoint: {model_path}")
        return run_predict(cfg, uni_path, model_path, output_dir=out_dir)

    seed_everything(int(cl["seed"]))
    device = resolve_device(cl.get("device", "cuda"))
    dataset = load_uni_features(uni_path)

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Method: {method}")
    print(f"Device: {device}")
    print(f"Output: {out_dir}", flush=True)

    result = run_scan(
        dataset.features,
        dataset.coords,
        dataset.slide_names,
        cl,
        out_dir,
        device,
    )

    semantic = cfg.get("semantic", {})
    if semantic.get("tumor_cluster") is not None:
        cl["tumor_cluster"] = int(semantic["tumor_cluster"])
    cl["visualization"] = cfg.get("visualization", {})

    save_standard_outputs(dataset, result, cl, method, out_dir)
    make_four_visualizations(dataset, result["latent"], result["labels"], result["probabilities"], cl, out_dir)
    print("Completed.")
    return out_dir
