"""Unified v14 evaluation: FP-reduction strategies on v13 checkpoint."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import ndimage
from scipy.stats import spearmanr
from sklearn.metrics import (
    average_precision_score,
    cohen_kappa_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from .data import patch_boxes
from .model import ProjectionHead
from .scoring import apply_strategy, load_features_full, predict, youden_threshold


def load_bd_gt(config):
    path = config["data"].get("bd_xlsx")
    if not path or not Path(path).is_file():
        return {}
    df = pd.read_excel(path)
    gt = {}
    for _, r in df.iterrows():
        sid = str(int(r["病理号"]))
        bd = str(r["肿瘤出芽"]).strip()
        if bd in ("Bd1", "Bd2", "Bd3"):
            try:
                cnt = float(r["每0.785mm²出芽数"])
            except (TypeError, ValueError):
                cnt = None
            if cnt is not None and not np.isfinite(cnt):
                cnt = None
            gt[sid] = (int(bd[-1]), cnt)
    return gt


def _binary(y, p, thr):
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    acc = (tp + tn) / len(y) if len(y) else 0.0
    return {"thr": thr, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": prec, "recall": rec, "f1": f1, "acc": acc}


def _slide_level(slides, sc, splits, bd_gt):
    slide_score = {}
    for s, v in zip(slides, sc):
        slide_score.setdefault(s, []).append(float(v))
    slide_score = {s: float(np.sum(v)) for s, v in slide_score.items()}
    scored = [s for s in slide_score if s in bd_gt and bd_gt[s][1] is not None]
    out = {}
    if len(scored) >= 3:
        hs = np.array([slide_score[s] for s in scored])
        cnt = np.array([bd_gt[s][1] for s in scored])
        out["spearman_count"] = float(spearmanr(hs, cnt).statistic)
    train_slides = {s for s, sp in zip(slides, splits) if sp == "train"}
    train_sc = {s: v for s, v in slide_score.items() if s in train_slides and s in bd_gt}
    if len(train_sc) >= 6:
        vals = sorted(train_sc.values())
        cands = [(vals[i] + vals[i + 1]) / 2 for i in range(len(vals) - 1)]
        best = None
        for i in range(len(cands)):
            for j in range(i + 1, len(cands)):
                t1, t2 = cands[i], cands[j]
                bd_pred = [1 if v < t1 else (2 if v < t2 else 3) for v in train_sc.values()]
                gt = [bd_gt[s][0] for s in train_sc if s in bd_gt]
                pred_sub = [p for p, s in zip(bd_pred, train_sc) if s in bd_gt]
                k = cohen_kappa_score(gt, pred_sub, weights="quadratic")
                if best is None or k > best[0]:
                    best = (k, t1, t2)
        if best is not None:
            _, t1, t2 = best
            gt_list, pred_list = [], []
            for s in slide_score:
                if s not in bd_gt:
                    continue
                v = slide_score[s]
                gt_list.append(bd_gt[s][0])
                pred_list.append(1 if v < t1 else (2 if v < t2 else 3))
            out["bd_kappa"] = float(cohen_kappa_score(gt_list, pred_list, weights="quadratic"))
            out["bd_n"] = int(len(gt_list))
            out["bd_t1"], out["bd_t2"] = float(t1), float(t2)
    return out, slide_score


def _gaussian_density(gx, gy, probs, sigma, size=512):
    from scipy.ndimage import gaussian_filter
    acc = np.zeros((size, size), dtype=np.float32)
    for x, y, p in zip(gx, gy, probs):
        xi = int(round(x)); yi = int(round(y))
        if 0 <= yi < size and 0 <= xi < size:
            acc[yi, xi] += float(p)
    return gaussian_filter(acc, sigma=sigma)


def _iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _nms_metrics(patches, gx, gy, probs, boxes_map, sigma=20.0, thr=0.5, min_size=3, size=512):
    hits1 = hits3 = n_gt_patches = 0
    tp = fp = fn = 0
    ious = []
    for pname, boxes in boxes_map.items():
        if not boxes:
            continue
        m = np.array([pp == pname for pp in patches])
        if m.sum() == 0:
            continue
        n_gt_patches += 1
        px, py, pr = gx[m], gy[m], probs[m]
        hm = _gaussian_density(px, py, pr, sigma, size)
        mx = hm.max()
        if mx <= 0:
            fn += len(boxes)
            continue
        hmn = hm / mx
        binm = hmn >= thr
        lab, ncomp = ndimage.label(binm)
        comps = []
        for cid in range(1, ncomp + 1):
            ys, xs = np.where(lab == cid)
            if len(ys) < min_size:
                continue
            s = float(hm[ys, xs].max())
            comps.append((int(xs.min()), int(ys.min()), int(xs.max() - xs.min()) + 1,
                          int(ys.max() - ys.min()) + 1, s))
        comps.sort(key=lambda t: -t[4])
        gt_boxes = [tuple(b) for b in boxes]
        matched = [False] * len(gt_boxes)
        for (cx, cy, cw, ch, s) in comps:
            best_iou, best_g = 0.0, -1
            for gi, gb in enumerate(gt_boxes):
                v = _iou((cx, cy, cw, ch), gb)
                if v > best_iou:
                    best_iou, best_g = v, gi
            if best_iou >= 0.1 and not matched[best_g]:
                tp += 1; matched[best_g] = True; ious.append(best_iou)
            else:
                fp += 1
        fn += sum(not mg for mg in matched)
        centers = [(cx + cw / 2, cy + ch / 2) for (cx, cy, cw, ch, s) in comps]
        inside = lambda c: any(x <= c[0] < x + w and y <= c[1] < y + h for (x, y, w, h) in gt_boxes)
        if centers and inside(centers[0]):
            hits1 += 1
        if any(inside(c) for c in centers[:3]):
            hits3 += 1
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"hit1": hits1 / max(n_gt_patches, 1), "hit3": hits3 / max(n_gt_patches, 1),
            "iou_mean": float(np.mean(ious)) if ious else 0.0,
            "region_tp": tp, "region_fp": fp, "region_fn": fn,
            "region_precision": prec, "region_recall": rec, "region_f1": f1,
            "fp_per_gt_patch": fp / max(n_gt_patches, 1)}


def run_eval(config, checkpoint, split="val", out_dir=None):
    device = "cuda"
    strategy = config["eval"].get("strategy", "standard")
    X, y, slides, splits, patches, gx, gy, types = load_features_full(config)
    head = ProjectionHead(in_dim=X.shape[1], hidden=int(config["model"]["hidden_dim"])).to(device)
    head.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["model"], strict=False)
    head.eval()
    logits, probs = predict(head, X)
    sc, keep, extra = apply_strategy(config, logits, probs, y, splits, patches, gx, gy, types)

    tr = np.array([s == "train" for s in splits])
    youden = youden_threshold(y[tr & keep], sc[tr & keep])

    m = np.array([s == split for s in splits]) & keep
    ys, pss = y[m], sc[m]
    auroc = roc_auc_score(ys, pss) if len(set(ys)) > 1 else float("nan")
    ap = average_precision_score(ys, pss)
    m05 = _binary(ys, pss, 0.5)
    myou = _binary(ys, pss, youden)

    result = {
        "strategy": strategy, "split": split, "extra": extra,
        "n": int(len(ys)), "pos": int(ys.sum()),
        "auroc": auroc, "ap": ap, "youden_thr": youden,
        "at_0.5": m05, "at_youden": myou,
    }

    bd_gt = load_bd_gt(config)
    kept_slides = [s for s, k in zip(slides, keep) if k]
    slide_metrics, slide_score = _slide_level(kept_slides, sc[keep],
                                              np.array(splits)[keep], bd_gt)
    result["slide"] = slide_metrics

    if strategy == "nms":
        boxes_map = patch_boxes(config)
        sigma = float(config["eval"].get("nms_sigma", 20.0))
        thr = float(config["eval"].get("nms_thr", 0.5))
        min_size = int(config["eval"].get("nms_min_size", 3))
        result["localization"] = _nms_metrics(patches, gx, gy, probs, boxes_map,
                                               sigma=sigma, thr=thr, min_size=min_size)

    print(json.dumps(result, indent=2))

    if out_dir is not None:
        p = Path(out_dir); p.mkdir(parents=True, exist_ok=True)
        _plots(ys, pss, auroc, ap, myou, p)
        _plot_slide_scatter(slide_score, bd_gt, p / "slide_scatter.png")
        if "bd_kappa" in slide_metrics:
            _plot_bd_confusion(slide_score, bd_gt, slide_metrics["bd_t1"],
                               slide_metrics["bd_t2"], p / "bd_confusion.png")
        if strategy == "calibrate":
            _plot_threshold_sweep(ys, pss, p / "threshold_sweep.png")
        (p / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"metrics -> {p}")
    return result


def _plots(ys, pss, auroc, ap, myou, p):
    fpr, tpr, _ = roc_curve(ys, pss)
    plt.figure(figsize=(5, 5))
    plt.plot(fpr, tpr, lw=2, label=f"AUC={auroc:.3f}")
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title("ROC (nucleus budding)")
    plt.legend(); plt.grid(True); plt.tight_layout(); plt.savefig(p / "roc.png", dpi=150); plt.close()
    pr, rc, _ = precision_recall_curve(ys, pss)
    plt.figure(figsize=(5, 5))
    plt.plot(rc, pr, lw=2, label=f"AP={ap:.3f}")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("PR (nucleus budding)")
    plt.legend(); plt.grid(True); plt.tight_layout(); plt.savefig(p / "pr.png", dpi=150); plt.close()
    pred = (pss >= myou["thr"]).astype(int)
    cm = confusion_matrix(ys, pred, labels=[1, 0])
    plt.figure(figsize=(5, 4.5))
    plt.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(int(cm[i, j])), ha="center", va="center", fontsize=16)
    plt.xticks([0, 1], ["Pred budding", "Pred non-budding"])
    plt.yticks([0, 1], ["True budding", "True non-budding"])
    plt.title(f"Confusion @ Youden thr={myou['thr']:.3f}")
    plt.colorbar(); plt.tight_layout(); plt.savefig(p / "confusion.png", dpi=150); plt.close()


def _plot_threshold_sweep(ys, pss, out_path):
    thrs = np.linspace(0.01, 0.99, 99)
    prec, rec, f1 = [], [], []
    for t in thrs:
        m = _binary(ys, pss, float(t))
        prec.append(m["precision"]); rec.append(m["recall"]); f1.append(m["f1"])
    plt.figure(figsize=(7, 4.5))
    plt.plot(thrs, prec, label="precision")
    plt.plot(thrs, rec, label="recall")
    plt.plot(thrs, f1, label="F1")
    plt.xlabel("threshold"); plt.ylabel("score"); plt.legend(); plt.grid(True)
    plt.title("precision/recall/F1 vs threshold")
    plt.tight_layout(); plt.savefig(out_path, dpi=150); plt.close()


def _plot_slide_scatter(slide_score, bd_gt, out_path):
    xs, ys_, cs = [], [], []
    for s, v in slide_score.items():
        if s not in bd_gt or bd_gt[s][1] is None:
            continue
        xs.append(float(bd_gt[s][1])); ys_.append(v); cs.append(bd_gt[s][0])
    if not xs:
        return
    colors = {1: "tab:blue", 2: "tab:orange", 3: "tab:red"}
    plt.figure(figsize=(6.5, 5))
    for i in range(len(xs)):
        plt.scatter(xs[i], ys_[i], c=colors.get(cs[i], "gray"), s=40)
    plt.xlabel("GT bud count / 0.785mm2"); plt.ylabel("slide budding density")
    plt.title("Slide budding density vs GT"); plt.grid(True)
    plt.tight_layout(); plt.savefig(out_path, dpi=150); plt.close()


def _plot_bd_confusion(slide_score, bd_gt, t1, t2, out_path):
    gt, pr = [], []
    for s, v in slide_score.items():
        if s not in bd_gt:
            continue
        gt.append(bd_gt[s][0]); pr.append(1 if v < t1 else (2 if v < t2 else 3))
    cm = confusion_matrix(gt, pr, labels=[1, 2, 3])
    plt.figure(figsize=(4.6, 4.2))
    plt.imshow(cm, cmap="Blues")
    for i in range(3):
        for j in range(3):
            plt.text(j, i, str(int(cm[i, j])), ha="center", va="center", fontsize=14)
    plt.xticks([0, 1, 2], ["Bd1", "Bd2", "Bd3"]); plt.yticks([0, 1, 2], ["Bd1", "Bd2", "Bd3"])
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.title("Slide Bd confusion")
    plt.colorbar(); plt.tight_layout(); plt.savefig(out_path, dpi=150); plt.close()
