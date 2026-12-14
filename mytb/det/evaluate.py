"""Full-slide per-bud AP/FROC with coverage-aware reporting."""
from __future__ import annotations

import numpy as np


def iou(a, b) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(aa + bb - inter, 1e-12)


def _match(gt, pred, iou_thr):
    pred = sorted(pred, key=lambda p: -p["score"])
    if not pred or not gt:
        return np.zeros(len(pred), dtype=bool), 0, len(gt)
    P = np.asarray([p["bbox"] for p in pred], dtype=np.float32)
    G = np.asarray([list(g) for g in gt], dtype=np.float32)
    x0 = np.maximum(P[:, None, 0], G[None, :, 0])
    y0 = np.maximum(P[:, None, 1], G[None, :, 1])
    x1 = np.minimum(P[:, None, 2], G[None, :, 2])
    y1 = np.minimum(P[:, None, 3], G[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area_p = np.clip(P[:, 2] - P[:, 0], 0, None) * np.clip(P[:, 3] - P[:, 1], 0, None)
    area_g = np.clip(G[:, 2] - G[:, 0], 0, None) * np.clip(G[:, 3] - G[:, 1], 0, None)
    ious = inter / np.maximum(area_p[:, None] + area_g[None, :] - inter, 1e-12)
    used = np.zeros(G.shape[0], dtype=bool)
    tp = np.zeros(len(pred), dtype=bool)
    for pi in range(len(pred)):
        cand = np.where((ious[pi] >= iou_thr) & ~used)[0]
        if cand.size:
            gi = cand[np.argmax(ious[pi][cand])]
            tp[pi] = True
            used[gi] = True
    return tp, int(used.sum()), int(G.shape[0] - used.sum())


def compute_ap(gt_boxes, pred_boxes, iou_thr: float = 0.5) -> float:
    if not gt_boxes:
        return 0.0
    if not pred_boxes:
        return 0.0
    tp, _, fn = _match(gt_boxes, pred_boxes, iou_thr)
    order = np.argsort([-p["score"] for p in pred_boxes])
    tp = tp[order]
    n_gt = len(gt_boxes)
    tp_cum = np.cumsum(tp).astype(float)
    fp_cum = np.cumsum(~tp).astype(float)
    recall = tp_cum / n_gt
    precision = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
    recall = np.concatenate(([0.0], recall, [1.0]))
    precision = np.concatenate(([0.0], precision, [0.0]))
    for i in range(len(precision) - 2, -1, -1):
        precision[i] = max(precision[i], precision[i + 1])
    ap = 0.0
    for t in np.arange(0.0, 1.01, 0.1):
        idx = np.where(recall >= t)[0]
        ap += precision[idx[0]] / 11.0 if len(idx) else 0.0
    return float(ap)


def compute_froc(per_slide_gt: dict, per_slide_pred: dict, iou_thr: float = 0.3):
    total_gt = sum(len(v) for v in per_slide_gt.values())
    slides = sorted(per_slide_gt.keys())
    events = []
    for s in slides:
        pred = sorted(per_slide_pred.get(s, []), key=lambda p: -p["score"])
        tp, _, _ = _match(per_slide_gt.get(s, []), pred, iou_thr)
        for p, t in zip(pred, tp):
            events.append((float(p["score"]), bool(t)))
    events.sort(key=lambda e: -e[0])
    rows = []
    tp = fp = 0
    rows.append({
        "confidence_threshold": float("inf"),
        "tp": 0, "fp": 0, "fn": total_gt,
        "recall": 0.0, "precision": 0.0, "fp_per_wsi": 0.0,
    })
    for score, is_tp in events:
        tp += int(is_tp)
        fp += int(not is_tp)
        rows.append({
            "confidence_threshold": score,
            "tp": tp,
            "fp": fp,
            "fn": total_gt - tp,
            "recall": tp / total_gt if total_gt else 0.0,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "fp_per_wsi": fp / len(slides) if slides else 0.0,
        })
    return rows


def coverage_report(covered_gt: int, all_gt: int) -> dict:
    return {
        "covered_gt": int(covered_gt),
        "all_gt": int(all_gt),
        "coverage_rate": (covered_gt / all_gt) if all_gt else 0.0,
    }


def compute_confusion_matrix(per_slide_gt: dict, per_slide_pred: dict,
                             iou_thr: float = 0.3, conf_thr: float = 0.25) -> dict:
    """Object-level 2x2 confusion matrix with TB as the positive class.

    TN is defined as the low-score candidate boxes (< conf_thr) that are never
    matched to a ground-truth TB, i.e. correctly rejected background candidates.
    """
    tp = fp = fn = tn = 0
    for slide in per_slide_gt:
        gt = per_slide_gt.get(slide, [])
        preds = per_slide_pred.get(slide, [])
        above = [p for p in preds if p["score"] >= conf_thr]
        below = [p for p in preds if p["score"] < conf_thr]
        tp_mask, _, fn_ = _match(gt, above, iou_thr)
        tp += int(tp_mask.sum())
        fp += len(above) - int(tp_mask.sum())
        fn += fn_
        tn += len(below)
    return {"TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)}


def plot_pr_curve(rows, out_path) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    recall = [r["recall"] for r in rows]
    precision = [r["precision"] for r in rows]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, marker=".", lw=1.5)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall curve")
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return str(out_path)


def plot_confusion_matrix(conf: dict, out_path, class_name: str = "TB") -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = np.array([[conf["TP"], conf["FN"]], [conf["FP"], conf["TN"]]], dtype=np.int64)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(m, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Pred TB", "Pred background"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["True TB", "True background"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(int(m[i, j])), ha="center", va="center", fontsize=16)
    ax.set_title(f"Confusion matrix ({class_name} = positive)")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return str(out_path)
