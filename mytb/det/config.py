from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class DetConfig:
    front_csv: str
    patch_root: str
    annotation_root: str
    dataset_root: str
    split_csv: str
    seed: int = 42
    train_frac: float = 0.8
    val_frac: float = 0.1
    patch_size: int = 512
    in_channels: int = 4
    uni_ckpt: str = ""
    uni_train_mode: str = "full"
    prototype_path: str = ""
    num_queries: int = 300
    nheads: int = 8
    enc_layers: int = 6
    dec_layers: int = 6
    two_stage: bool = True
    dn: bool = True
    backbone: str = "resnet50"
    lora_rank: int = 16
    lora_alpha: int = 16
    prototype_num: int = 3
    context_ratio: float = 0.5
    hard_negative_enabled: bool = False
    hard_negative_classes: list = field(default_factory=lambda: ["inflammation", "fibroblast", "poorly_differentiated", "degeneration", "adenoid"])
    eval_iou: float = 0.3
    eval_conf: float = 0.25
    gt_assignment: str = "center"
    gt_min_frac: float = 0.5

    @classmethod
    def from_dict(cls, d: dict) -> "DetConfig":
        d = dict(d)
        for k in ("seed", "patch_size", "in_channels", "num_queries", "nheads", "enc_layers", "dec_layers",
                  "lora_rank", "lora_alpha", "prototype_num"):
            if k in d:
                d[k] = _as(d[k], int)
        for k in ("train_frac", "val_frac", "context_ratio", "gt_min_frac"):
            if k in d:
                d[k] = _as(d[k], float)
        for k in ("two_stage", "dn", "hard_negative_enabled"):
            if k in d:
                d[k] = bool(d[k])
        lora = d.pop("lora", {}) or {}
        proto = d.pop("prototype", {}) or {}
        hn = d.pop("hard_negative", {}) or {}
        ev = d.pop("eval", {}) or {}
        viz = d.pop("viz", {}) or {}
        swin_pretrained_path = d.pop("swin_pretrained_path", None)
        nucleus = d.pop("nucleus", {}) or {}
        d["uni_ckpt"] = str(d.pop("uni_ckpt", "") or "")
        d["uni_train_mode"] = str(d.pop("uni_train_mode", "full") or "full")
        d["lora_rank"] = int(lora.get("rank", d.get("lora_rank", 16)))
        d["lora_alpha"] = int(lora.get("alpha", d.get("lora_alpha", 16)))
        d["prototype_num"] = int(proto.get("num", d.get("prototype_num", 3)))
        d["context_ratio"] = float(proto.get("context_ratio", d.get("context_ratio", 0.5)))
        d["hard_negative_enabled"] = bool(hn.get("enabled", d.get("hard_negative_enabled", False)))
        d["hard_negative_classes"] = list(hn.get("classes", d.get("hard_negative_classes", [])))
        d["eval_iou"] = float(ev.get("iou", d.get("eval_iou", 0.3)))
        d["eval_conf"] = float(ev.get("conf", d.get("eval_conf", 0.25)))
        d["gt_assignment"] = str(d.get("gt_assignment", "center"))
        if d["gt_assignment"] not in ("center", "inside"):
            raise ValueError(f"gt_assignment must be 'center' or 'inside', got {d['gt_assignment']!r}")
        return cls(**d)


def _as(v, t):
    if isinstance(v, t):
        return v
    return t(v)
