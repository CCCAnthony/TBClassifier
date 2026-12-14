"""Explicit region-retrieval evaluation; independent of the historical metric script.

Candidate bounding boxes are derived from thresholded Gaussian density, not
regressed by the network. All supplied split patches contribute to FP/FN counts.
"""
from collections import defaultdict
import numpy as np
from scipy import ndimage
from .eval import _gaussian_density, _iou


def candidate_regions(gx, gy, scores, sigma=20.0, threshold=0.5, min_size=3, size=512):
    hm = _gaussian_density(gx, gy, scores, sigma, size)
    if hm.max() <= 0:
        return []
    labels, n = ndimage.label(hm >= threshold * hm.max())
    candidates = []
    for idx in range(1, n + 1):
        yy, xx = np.where(labels == idx)
        if len(xx) < min_size:
            continue
        candidates.append((int(xx.min()), int(yy.min()), int(xx.max()-xx.min()+1),
                           int(yy.max()-yy.min()+1), float(hm[yy, xx].max())))
    return sorted(candidates, key=lambda c: -c[4])


def evaluate_regions(patches, gx, gy, scores, boxes_map, sigma=20.0, threshold=0.5,
                     min_size=3, iou_threshold=0.1, size=512):
    groups = defaultdict(list)
    for i, name in enumerate(patches):
        groups[str(name)].append(i)
    gx, gy, scores = map(np.asarray, (gx, gy, scores))
    tp = fp = fn = hit1 = hit3 = positive_patches = 0
    for name, boxes in boxes_map.items():
        ids = groups.get(str(name), [])
        candidates = candidate_regions(gx[ids], gy[ids], scores[ids], sigma, threshold, min_size, size) if ids else []
        if boxes:
            positive_patches += 1
            hits = [any(_iou(c[:4], b) >= iou_threshold for b in boxes) for c in candidates]
            hit1 += int(any(hits[:1])); hit3 += int(any(hits[:3]))
        unmatched = set(range(len(boxes)))
        for c in candidates:
            matches = [(i, _iou(c[:4], boxes[i])) for i in unmatched]
            best = max(matches, key=lambda t: t[1], default=(-1, 0.0))
            if best[0] >= 0 and best[1] >= iou_threshold:
                tp += 1; unmatched.remove(best[0])
            else:
                fp += 1
        fn += len(unmatched)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return dict(iou_threshold=iou_threshold, relative_heatmap_threshold=threshold, sigma=sigma,
                n_patches=len(boxes_map), positive_patches=positive_patches,
                tp=tp, fp=fp, fn=fn, precision=precision, recall=recall,
                f1=2*precision*recall/(precision+recall) if precision+recall else 0.0,
                hit_at_1=hit1/positive_patches if positive_patches else None,
                hit_at_3=hit3/positive_patches if positive_patches else None)
