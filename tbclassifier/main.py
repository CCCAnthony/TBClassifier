"""TBClassifier CLI: masks, nucleus caches, training, evaluation and visualization."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base = Path(path).resolve().parent
    for section, keys in {"data": ("records_csv", "patch_root", "feature_dir", "bd_xlsx", "source_feature_dir"), "model": ("uni_ckpt", "swin_ckpt", "checkpoint"), "hovernet": ("root", "weights"), "out": ("root",)}.items():
        for key in keys:
            value = cfg.get(section, {}).get(key)
            if value:
                cfg[section][key] = str((base / Path(value).expanduser()).resolve())
    return cfg


def cmd_masks(cfg, args):
    from .hover import run_mask_examples

    run_mask_examples(cfg, n_examples=args.n, split=args.split)


def cmd_prepare_nuclei(cfg, args):
    from .extract import run_extract
    run_extract(cfg, metadata_only=True)


def cmd_extract(cfg, args):
    from .extract import run_extract

    run_extract(cfg)


def cmd_extract_swin(cfg, args):
    from .extract_swin import run_extract_swin

    run_extract_swin(cfg)


def cmd_train_swin(cfg, args):
    from .train_swin import run_train_swin

    run_train_swin(cfg)


def cmd_eval_swin(cfg, args):
    from .infer_swin import run_eval_swin

    if args.checkpoint:
        cfg["model"]["checkpoint"] = str(Path(args.checkpoint).resolve())
    run_eval_swin(cfg, split=args.split, out_dir=args.out)


def cmd_viz_swin(cfg, args):
    from .infer_swin import run_viz_swin

    if args.checkpoint:
        cfg["model"]["checkpoint"] = str(Path(args.checkpoint).resolve())
    run_viz_swin(cfg, args.out or str(Path(cfg["out"]["root"]) / "viz"),
                 num_patches=args.num_patches, split=args.split)


def cmd_train(cfg, args):
    from .train import run_train

    run_train(cfg)


def cmd_eval(cfg, args):
    from .eval import run_eval

    run_eval(cfg, args.checkpoint, split=args.split, out_dir=args.out)


def cmd_viz(cfg, args):
    from .viz import run_viz

    run_viz(cfg, args.checkpoint, args.out or str(Path(cfg["out"]["root"]) / "viz"),
            num_patches=args.num_patches, thr=args.thr)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="tbclassifier")
    parser.add_argument("--config", default=str(Path(__file__).resolve().parent.parent / "config.yaml"))
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("masks", help="save example nucleus masks (visualization)")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--split", default="val")
    p.set_defaults(func=cmd_masks)

    p = sub.add_parser("prepare-nuclei", help="cache HoVer-Net nucleus coordinates and labels for Swin")
    p.set_defaults(func=cmd_prepare_nuclei)

    p = sub.add_parser("extract", help="nucleus-region UNI feature extraction")
    p.set_defaults(func=cmd_extract)

    p = sub.add_parser("extract-swin", help="re-extract per-nucleus features with frozen Swin")
    p.set_defaults(func=cmd_extract_swin)

    p = sub.add_parser("train-swin", help="fine-tune configured Swin on nucleus crops")
    p.set_defaults(func=cmd_train_swin)

    p = sub.add_parser("eval-swin")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--split", default="val", choices=["train", "val", "test"])
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_eval_swin)

    p = sub.add_parser("viz-swin")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--split", default="val", choices=["train", "val", "test"])
    p.add_argument("--out", default=None)
    p.add_argument("--num-patches", type=int, default=50)
    p.set_defaults(func=cmd_viz_swin)

    p = sub.add_parser("train", help="train budding head")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("eval")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", default="val", choices=["train", "val", "test"])
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("viz")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--num-patches", type=int, default=50)
    p.add_argument("--thr", type=float, default=0.5)
    p.set_defaults(func=cmd_viz)

    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    args.func(cfg, args)


if __name__ == "__main__":
    main()
