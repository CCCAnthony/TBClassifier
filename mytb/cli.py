"""Command-line entrypoints: tile / features / cluster / remap / front."""
from __future__ import annotations

import argparse
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "16")
os.environ.setdefault("OMP_NUM_THREADS", "16")
os.environ.setdefault("MKL_NUM_THREADS", "16")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "16")

from pathlib import Path

from . import clustering, features, inference, remap
from .det.config import DetConfig
from .det import data as det_data
from .det import evaluate as det_eval
from .det import train as det_train
from .config import PROJECT_ROOT, load_config, path_of
from .front.config import FrontConfig
from .front.pipeline import run_invasive_front


def cmd_tile(args):
    from . import tiling
    cfg = load_config(args.config)
    tiling.run_tiling(cfg, only_case=args.only)


def cmd_features(args):
    cfg = load_config(args.config)
    features.run_features(cfg, only_case=args.only)


def cmd_cluster(args):
    cfg = load_config(args.config)
    clustering.run_clustering(
        cfg,
        uni_path=args.uni_path,
        method=args.method,
        model_path=args.model_path,
    )


def cmd_predict(args):
    cfg = load_config(args.config)
    inference.run_predict(
        cfg,
        uni_path=args.uni_path or path_of(cfg, "feature_root"),
        model_path=args.model_path,
        tumor_cluster=args.tumor_cluster,
        output_dir=args.output_dir,
    )


def cmd_remap(args):
    cfg = load_config(args.config)
    method_dir = Path(args.method_dir) if args.method_dir else path_of(cfg, "output_root") / cfg["clustering"]["method"]
    tumor_cluster = args.tumor_cluster
    if tumor_cluster is None:
        tumor_cluster = cfg.get("semantic", {}).get("tumor_cluster")
    if tumor_cluster is None:
        raise SystemExit("--tumor-cluster is required (or set semantic.tumor_cluster in config.yaml).")
    viz_cfg = dict(cfg.get("visualization", {}))
    viz_cfg["seed"] = int(cfg["clustering"]["seed"])
    remap.run_remap(method_dir, tumor_cluster, viz_cfg=viz_cfg)


def cmd_front(args):
    cfg = load_config(args.config)
    method_dir = Path(args.method_dir) if args.method_dir else path_of(cfg, "output_root") / cfg["clustering"]["method"]
    semantic_map_path = method_dir / "semantic_map.json"
    tumor_cluster = None
    if semantic_map_path.exists():
        import json

        tumor_cluster = json.loads(semantic_map_path.read_text(encoding="utf-8")).get("tumor_cluster")
    if tumor_cluster is None:
        tumor_cluster = cfg.get("semantic", {}).get("tumor_cluster")
    if tumor_cluster is None:
        raise SystemExit("tumor_cluster not set. Run 'remap --tumor-cluster <id>' first (or set semantic.tumor_cluster).")

    patch_root = path_of(cfg, "patch_root")
    manifest_path = patch_root / "manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest.csv not found: {manifest_path} (run tile first)")

    front_cfg = cfg["front"]
    tiling_cfg = cfg["tiling"]
    run_invasive_front(FrontConfig(
        method_dir=method_dir,
        patch_root=patch_root,
        manifest_path=manifest_path,
        assignments=Path(args.assignments) if args.assignments else None,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        tumor_cluster=int(tumor_cluster),
        front_um=float(front_cfg["front_um"]),
        patch_size=int(tiling_cfg["patch_size"]),
        stride=int(tiling_cfg["stride"]),
        min_tumor_component_patches=int(front_cfg["min_tumor_component_patches"]),
        dpi=int(front_cfg["dpi"]),
        copy_patches=bool(front_cfg["copy_patches"]),
        collect_only_tb=bool(front_cfg.get("collect_only_tb", False)),
        annotation_root=_resolve_det_path(cfg, front_cfg.get("annotation_root", "tb_bbox_annotation")),
    ))


def _resolve_det_path(cfg: dict, value: str) -> str:
    p = Path(value).expanduser()
    return str(p) if p.is_absolute() else str((Path(cfg.get("_config_base", PROJECT_ROOT)) / p).resolve())


def _make_det_cfg(cfg: dict) -> DetConfig:
    det_cfg = DetConfig.from_dict(cfg["det"])
    det_cfg.front_csv = _resolve_det_path(cfg, det_cfg.front_csv)
    det_cfg.patch_root = _resolve_det_path(cfg, det_cfg.patch_root)
    det_cfg.dataset_root = _resolve_det_path(cfg, det_cfg.dataset_root)
    det_cfg.split_csv = _resolve_det_path(cfg, det_cfg.split_csv)
    det_cfg.annotation_root = _resolve_det_path(cfg, det_cfg.annotation_root)
    if det_cfg.uni_ckpt:
        det_cfg.uni_ckpt = _resolve_det_path(cfg, det_cfg.uni_ckpt)
    proto_out = (cfg["det"].get("prototype") or {}).get("output")
    if proto_out:
        det_cfg.prototype_path = _resolve_det_path(cfg, proto_out)
    if cfg.get("front", {}).get("collect_only_tb", False):
        tb_only = Path(det_cfg.front_csv).parent / "invasive_front_patches_tb_only.csv"
        if tb_only.exists():
            det_cfg.front_csv = str(tb_only)
    return det_cfg


def cmd_det_build(args):
    cfg = load_config(args.config)
    det_cfg = _make_det_cfg(cfg)
    det_data.build_records(det_cfg)


def cmd_det_train(args):
    cfg = load_config(args.config)
    det_cfg = _make_det_cfg(cfg)
    swin_path = cfg["det"].get("swin_pretrained_path") or None
    if swin_path:
        swin_path = _resolve_det_path(cfg, swin_path)
    det_train.run_training(det_cfg, swin_pretrained_path=swin_path)


def cmd_det_eval(args):
    cfg = load_config(args.config)
    det_cfg = _make_det_cfg(cfg)
    ann_root = Path(det_cfg.annotation_root)
    preds_dir = Path(args.preds)
    if not preds_dir.is_dir():
        raise SystemExit(f"predictions dir not found: {preds_dir}")
    per_gt, per_pred = {}, {}
    for gf in sorted(ann_root.glob("*.geojson")):
        slide = gf.stem
        boxes = det_data.load_geojson_boxes(gf)
        per_gt[slide] = [(b[0], b[1], b[2], b[3]) for b in boxes]
    for jf in sorted(preds_dir.glob("*.json")):
        slide = jf.stem
        import json as _json
        dets = _json.loads(jf.read_text(encoding="utf-8"))
        per_pred[slide] = [{"bbox": d["bbox"], "score": float(d["score"])} for d in dets]
    rows = det_eval.compute_froc(per_gt, per_pred, iou_thr=det_cfg.eval_iou)
    conf = det_eval.compute_confusion_matrix(
        per_gt, per_pred, iou_thr=det_cfg.eval_iou, conf_thr=det_cfg.eval_conf
    )
    eval_cfg = cfg["det"].get("eval", {})
    out_dir = Path(args.out_dir) if args.out_dir else _resolve_det_path(cfg, eval_cfg.get("out_dir", "detr_runs/eval"))
    out_dir.mkdir(parents=True, exist_ok=True)
    det_eval.plot_pr_curve(rows, out_dir / "pr_curve.png")
    det_eval.plot_confusion_matrix(conf, out_dir / "confusion_matrix.png")
    if args.log:
        from .det.train_plots import plot_loss_curve

        plot_loss_curve(args.log, out_dir / "loss_curve.png")
    for r in rows[:: max(1, len(rows) // 8)]:
        print(r)
    print("confusion matrix (TB positive):", conf)
    print("plots ->", out_dir)


def _viz_images(det_cfg, n: int):
    records_csv = Path(det_cfg.dataset_root) / "records.csv"
    if not records_csv.exists():
        return []
    import pandas as pd

    df = pd.read_csv(records_csv)
    pos = df[df["n_boxes"] > 0]
    return pos["image_path"].head(int(n)).tolist()


def cmd_det_viz(args):
    cfg = load_config(args.config)
    det_cfg = _make_det_cfg(cfg)
    viz = cfg["det"].get("viz", {})
    images = list(args.images) if args.images else _viz_images(det_cfg, int(viz.get("samples", 3)))
    if not images:
        raise SystemExit("No images: pass --images or run det-build first.")
    out_dir = args.out or viz.get("output_dir", "detr_runs/viz")
    from .det.visualize_deformable import run_visualization

    ns = _deformable_ns(cfg, det_cfg, backbone=args.backbone,
                        uni_ckpt=args.uni_ckpt, prototype_path=args.prototype_path)
    run_visualization(
        args.checkpoint, images, out_dir,
        ns,
        topk_features=int(viz.get("topk_features", 8)),
        records_csv=str(Path(det_cfg.dataset_root) / "records.csv"),
    )


def cmd_det_prototypes(args):
    cfg = load_config(args.config)
    det_cfg = _make_det_cfg(cfg)
    proto = cfg["det"].get("prototype", {})
    front_csv = _resolve_det_path(cfg, cfg["det"]["front_csv"])
    patch_root = Path(cfg["paths"]["patch_root"])
    uni_ckpt = det_cfg.uni_ckpt or _resolve_det_path(
        cfg, proto.get("uni_ckpt", "mytb/uni/assets/ckpts/uni/pytorch_model.bin"))
    out = _resolve_det_path(cfg, proto.get("output", "data/detr_runs/prototypes_per_slide.npz"))
    from .det.build_prototypes_per_slide import build_per_slide_prototypes

    build_per_slide_prototypes(
        front_csv, patch_root, uni_ckpt, out,
        k=int(proto.get("num", 3)),
        n_samples=int(proto.get("n_samples", 100)),
        seed=int(proto.get("seed", 42)),
        img_size=int(proto.get("img_size", 512)),
        device=str(proto.get("device", "cuda")),
        backbone_ckpt=_resolve_det_path(cfg, proto["backbone_ckpt"]) if proto.get("backbone_ckpt") else None,
    )


def _deformable_ns(cfg, det_cfg, backbone=None, uni_ckpt=None, prototype_path=None, score_min=0.001):
    import math
    import types

    return types.SimpleNamespace(
        dataset_file='coco', coco_path=det_cfg.dataset_root, cache_mode=False,
        backbone=backbone or det_cfg.backbone,
        in_channels=det_cfg.in_channels, img_size=det_cfg.patch_size,
        num_classes=2, num_queries=int(det_cfg.num_queries), nheads=int(det_cfg.nheads),
        enc_layers=int(det_cfg.enc_layers), dec_layers=int(det_cfg.dec_layers),
        num_feature_levels=4, two_stage=det_cfg.two_stage, with_box_refine=det_cfg.two_stage,
        aux_loss=True,
        position_embedding='sine', position_embedding_scale=2 * math.pi,
        hidden_dim=256, dim_feedforward=1024, dropout=0.1, dec_n_points=4, enc_n_points=4,
        dilation=False, masks=False, lr_backbone=1e-5,
        uni_ckpt=uni_ckpt or det_cfg.uni_ckpt, uni_train_mode=det_cfg.uni_train_mode, uni_layer_decay=0.65,
        uni_deform_ratio=0.5, uni_lora_rank=16, uni_lora_alpha=16,
        prototype_path=prototype_path or det_cfg.prototype_path or None,
        set_cost_class=2, set_cost_bbox=5, set_cost_giou=2,
        cls_loss_coef=2, bbox_loss_coef=5, giou_loss_coef=2, focal_alpha=0.25,
        mask_loss_coef=1, dice_loss_coef=1, frozen_weights=None,
        device='cuda', score_min=score_min,
    )


def cmd_det_predict(args):
    cfg = load_config(args.config)
    det_cfg = _make_det_cfg(cfg)
    from .det.predict_deformable import run_predict

    ns = _deformable_ns(cfg, det_cfg, backbone=args.backbone,
                        uni_ckpt=args.uni_ckpt, prototype_path=args.prototype_path,
                        score_min=args.score_min)
    run_predict(args.checkpoint, args.split, args.out, ns)


def cmd_det_nucleus_filter(args):
    cfg = load_config(args.config)
    det_cfg = _make_det_cfg(cfg)
    nucleus_cfg = cfg["det"].get("nucleus", {})
    from .det.nucleus_filter import filter_predictions

    filter_predictions(
        args.preds,
        str(Path(det_cfg.dataset_root) / "records.csv"),
        args.out,
        cfg=nucleus_cfg,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mytb", description="Invasive-front pipeline (method unchanged, 512/512 tiling).")
    parser.add_argument("--config", default=None, help="Path to config.yaml (default: project config.yaml)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("tile", help="SVS -> level-0 PNG patches + per-slide MPP manifest")
    p.add_argument("--only", default=None, help="Process a single slide id")
    p.set_defaults(func=cmd_tile)

    p = sub.add_parser("features", help="Extract frozen UNI (1024d) features")
    p.add_argument("--only", default=None, help="Process a single slide id")
    p.set_defaults(func=cmd_features)

    p = sub.add_parser("cluster", help="Run SCAN (k=2)")
    p.add_argument("--uni-path", default=None)
    p.add_argument("--method", default=None, choices=["scan"])
    p.add_argument("--model-path", default=None, help="Reuse a trained model.pt (skip training)")
    p.set_defaults(func=cmd_cluster)

    p = sub.add_parser("predict", help="Apply a trained model.pt to UNI features")
    p.add_argument("--model-path", required=True)
    p.add_argument("--uni-path", default=None)
    p.add_argument("--tumor-cluster", type=int, default=None)
    p.add_argument("--output-dir", default=None)
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("remap", help="Write assignments_tumor_mapped.csv + semantic_map.json")
    p.add_argument("--tumor-cluster", type=int, default=None)
    p.add_argument("--method-dir", default=None)
    p.set_defaults(func=cmd_remap)

    p = sub.add_parser("front", help="Topological refinement + 500um tumor-side front")
    p.add_argument("--method-dir", default=None)
    p.add_argument("--assignments", default=None)
    p.add_argument("--output-dir", default=None)
    p.set_defaults(func=cmd_front)

    p = sub.add_parser("det-build", help="Build TB detection records + patient-level split")
    p.set_defaults(func=cmd_det_build)

    p = sub.add_parser("det-train", help="Print the vendored Deformable-DETR training command")
    p.set_defaults(func=cmd_det_train)

    p = sub.add_parser("det-eval", help="Full-slide per-bud AP/FROC")
    p.add_argument("--preds", required=True, help="Directory of per-slide prediction JSON")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--log", default=None, help="Path to DETR log.txt for the loss curve")
    p.set_defaults(func=cmd_det_eval)

    p = sub.add_parser("det-viz", help="Generate model-interpretability figures")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--images", nargs="*", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--backbone", default=None)
    p.add_argument("--uni-ckpt", default=None)
    p.add_argument("--prototype-path", default=None)
    p.set_defaults(func=cmd_det_viz)

    p = sub.add_parser("det-prototypes", help="Build per-slide prototypes from random non-front patches")
    p.set_defaults(func=cmd_det_prototypes)

    p = sub.add_parser("det-predict", help="Run trained DETR on a split and dump per-slide detections")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--out", required=True)
    p.add_argument("--backbone", default=None, help="Override det.backbone (e.g. uni_adapter)")
    p.add_argument("--uni-ckpt", default=None, help="Override UNI weights path")
    p.add_argument("--prototype-path", default=None, help="Override per-slide prototype .npz path")
    p.add_argument("--device", default="cuda")
    p.add_argument("--score-min", type=float, default=0.001)
    p.set_defaults(func=cmd_det_predict)

    p = sub.add_parser("det-nucleus-filter", help="[deprecated] Keep detections with 1-4 H-channel nuclei")
    p.add_argument("--preds", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_det_nucleus_filter)

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
