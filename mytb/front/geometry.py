import math
from typing import Dict, List, Set

import numpy as np
import pandas as pd

from .topology import Cell, neighbors4

def find_tumor_front_inner_boundary_edges(
    grid: Dict[Cell, int],
    tumor_front_cells: Set[Cell],
    valid_tumor_cells: Set[Cell],
    patch_size: int,
    stride: int,
) -> List[dict]:
    """Extract the INNER boundary of the tumor-side invasive-front band.

    ``tumor_front_cells`` are valid tumor-like grid cells whose patch-center
    distance to the refined tumor boundary is <= FRONT_UM.

    The returned boundary is placed between a selected tumor-front cell and a
    neighboring valid tumor cell that lies outside the selected FRONT_UM band.
    Coordinates are WSI level-0 pixels.  For overlapping patches
    (stride < patch_size), the boundary lies halfway between neighboring patch
    centers, matching the topology used elsewhere in this project.
    """
    edges = []
    seen = set()
    half_step = stride / 2.0

    for cell in sorted(tumor_front_cells):
        c, r = cell
        cx, cy = _cell_center(cell, patch_size, stride)

        candidates = [
            ((c - 1, r), "vertical",   cx - half_step, cy - half_step, cx - half_step, cy + half_step),
            ((c + 1, r), "vertical",   cx + half_step, cy - half_step, cx + half_step, cy + half_step),
            ((c, r - 1), "horizontal", cx - half_step, cy - half_step, cx + half_step, cy - half_step),
            ((c, r + 1), "horizontal", cx - half_step, cy + half_step, cx + half_step, cy + half_step),
        ]

        for nb, orientation, ax, ay, bx, by in candidates:
            # The inner front boundary exists only where both sides are valid
            # tumor tissue, but only one side is inside the FRONT_UM band.
            if nb not in valid_tumor_cells:
                continue
            if nb in tumor_front_cells:
                continue

            a = (float(ax), float(ay))
            b = (float(bx), float(by))
            key = tuple(sorted((a, b)))
            if key in seen:
                continue
            seen.add(key)

            edges.append({
                "orientation": orientation,
                "front_cell_col": int(c),
                "front_cell_row": int(r),
                "inner_tumor_cell_col": int(nb[0]),
                "inner_tumor_cell_row": int(nb[1]),
                "front_index": int(grid[cell]),
                "inner_tumor_index": int(grid[nb]),
                "ax": float(ax),
                "ay": float(ay),
                "bx": float(bx),
                "by": float(by),
            })

    return edges


def _cell_center(cell: Cell, patch_size: int, stride: int):
    """Return the WSI level-0 center of a sampled patch/grid cell.

    The patch origin is (col * stride, row * stride).  When patches overlap
    (stride < patch_size), topology still lives on the regular sampling lattice.
    Boundary geometry is therefore placed halfway between neighboring patch
    centers rather than on a physical patch edge.
    """
    c, r = cell
    return (
        c * stride + patch_size / 2.0,
        r * stride + patch_size / 2.0,
    )


def _make_boundary_edge(
    tumor_cell: Cell,
    non_tumor_cell: Cell,
    patch_size: int,
    stride: int,
    tumor_index: int,
    non_tumor_index: int,
    tumor_component_id: int,
) -> dict:
    tc, tr = tumor_cell
    nc, nr = non_tumor_cell

    tx, ty = _cell_center(tumor_cell, patch_size, stride)
    nx, ny = _cell_center(non_tumor_cell, patch_size, stride)
    half_step = stride / 2.0

    if nr == tr and abs(nc - tc) == 1:
        # Vertical decision boundary halfway between the two patch centers.
        ax = bx = (tx + nx) / 2.0
        ay, by = ty - half_step, ty + half_step
        orientation = "vertical"
    elif nc == tc and abs(nr - tr) == 1:
        # Horizontal decision boundary halfway between the two patch centers.
        ay = by = (ty + ny) / 2.0
        ax, bx = tx - half_step, tx + half_step
        orientation = "horizontal"
    else:
        raise ValueError(f"Cells are not 4-neighbors: {tumor_cell}, {non_tumor_cell}")

    return {
        "orientation": orientation,
        "tumor_cell_col": tc,
        "tumor_cell_row": tr,
        "non_tumor_cell_col": nc,
        "non_tumor_cell_row": nr,
        "tumor_index": int(tumor_index),
        "non_tumor_index": int(non_tumor_index),
        "tumor_component_id": int(tumor_component_id),
        "ax": float(ax), "ay": float(ay), "bx": float(bx), "by": float(by),
    }


def find_raw_cross_cluster_edges(
    slide_df: pd.DataFrame,
    grid: Dict[Cell, int],
    patch_size: int,
    stride: int,
) -> List[dict]:
    labels = slide_df["cluster_id"].astype(int).to_dict()
    edges, seen_pairs = [], set()
    half_step = stride / 2.0

    for cell, idx_a in grid.items():
        for nb in neighbors4(cell):
            idx_b = grid.get(nb)
            if idx_b is None:
                continue
            pair = tuple(sorted([cell, nb]))
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)

            la, lb = int(labels[idx_a]), int(labels[idx_b])
            if la == lb:
                continue

            c1, r1 = cell
            c2, r2 = nb
            x1, y1 = _cell_center(cell, patch_size, stride)
            x2, y2 = _cell_center(nb, patch_size, stride)

            if r1 == r2:
                x = (x1 + x2) / 2.0
                y_center = y1
                edges.append({
                    "orientation": "vertical",
                    "ax": float(x), "ay": float(y_center - half_step),
                    "bx": float(x), "by": float(y_center + half_step),
                    "cell_a_col": c1, "cell_a_row": r1,
                    "cell_b_col": c2, "cell_b_row": r2,
                    "index_a": idx_a, "index_b": idx_b,
                    "cluster_a": la, "cluster_b": lb,
                })
            else:
                y = (y1 + y2) / 2.0
                x_center = x1
                edges.append({
                    "orientation": "horizontal",
                    "ax": float(x_center - half_step), "ay": float(y),
                    "bx": float(x_center + half_step), "by": float(y),
                    "cell_a_col": c1, "cell_a_row": r1,
                    "cell_b_col": c2, "cell_b_row": r2,
                    "index_a": idx_a, "index_b": idx_b,
                    "cluster_a": la, "cluster_b": lb,
                })
    return edges


def find_refined_boundary_edges(
    grid: Dict[Cell, int],
    valid_tumor_cells: Set[Cell],
    external_non_tumor_cells: Set[Cell],
    cell_to_tumor_component: Dict[Cell, int],
    patch_size: int,
    stride: int,
) -> List[dict]:
    edges = []
    for tumor_cell in valid_tumor_cells:
        for nb in neighbors4(tumor_cell):
            if nb not in external_non_tumor_cells:
                continue
            edges.append(_make_boundary_edge(
                tumor_cell, nb, patch_size, stride,
                grid[tumor_cell], grid[nb],
                cell_to_tumor_component[tumor_cell],
            ))
    return edges


def _point_to_segment_distance_um(
    px: float, py: float,
    ax: float, ay: float, bx: float, by: float,
    mpp_x: float, mpp_y: float,
) -> float:
    p = np.array([px * mpp_x, py * mpp_y], dtype=np.float64)
    a = np.array([ax * mpp_x, ay * mpp_y], dtype=np.float64)
    b = np.array([bx * mpp_x, by * mpp_y], dtype=np.float64)
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom <= 0:
        return float(np.linalg.norm(p - a))
    t = float(np.dot(p - a, ab) / denom)
    t = min(1.0, max(0.0, t))
    return float(np.linalg.norm(p - (a + t * ab)))


def compute_front_distances(
    slide_df: pd.DataFrame,
    grid: Dict[Cell, int],
    edges: List[dict],
    patch_size: int,
    stride: int,
    front_um: float,
    mpp_x: float,
    mpp_y: float,
) -> Dict[int, float]:
    min_distance = {int(idx): math.inf for idx in slide_df.index}
    if not edges:
        return min_distance

    grid_step_um = min(stride * mpp_x, stride * mpp_y)
    radius_cells = int(math.ceil(front_um / grid_step_um)) + 2

    for edge in edges:
        cols = [edge["tumor_cell_col"], edge["non_tumor_cell_col"]]
        rows = [edge["tumor_cell_row"], edge["non_tumor_cell_row"]]
        cmin, cmax = min(cols) - radius_cells, max(cols) + radius_cells
        rmin, rmax = min(rows) - radius_cells, max(rows) + radius_cells

        for rr in range(rmin, rmax + 1):
            for cc in range(cmin, cmax + 1):
                idx = grid.get((cc, rr))
                if idx is None:
                    continue
                center_x = cc * stride + patch_size / 2.0
                center_y = rr * stride + patch_size / 2.0
                d_um = _point_to_segment_distance_um(
                    center_x, center_y,
                    edge["ax"], edge["ay"], edge["bx"], edge["by"],
                    mpp_x, mpp_y,
                )
                if d_um < min_distance[idx]:
                    min_distance[idx] = d_um
    return min_distance
