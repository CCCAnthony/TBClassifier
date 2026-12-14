import math
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch as LegendPatch

CLUSTER_0_COLOR = "#4472C4"
CLUSTER_1_COLOR = "#70AD47"
FRONT_COLOR = "#ED7D31"
TUMOR_BOUNDARY_COLOR = "#111111"
FRONT_INNER_BOUNDARY_COLOR = "#00A6A6"


def draw_three_color_map_with_boundary(
    slide_df: pd.DataFrame,
    cluster_ids: List[int],
    tumor_cluster: int,
    refined_edges: List[dict],
    front_inner_edges: List[dict],
    patch_size: int,
    stride: int,
    out_path: Path,
    front_um: float,
    dpi: int,
) -> None:
    cols = np.rint(slide_df["x_level0"].to_numpy(dtype=float) / stride).astype(int)
    rows = np.rint(slide_df["y_level0"].to_numpy(dtype=float) / stride).astype(int)
    cmin, cmax = int(cols.min()), int(cols.max())
    rmin, rmax = int(rows.min()), int(rows.max())

    image_grid = np.full((rmax - rmin + 1, cmax - cmin + 1), -1, dtype=np.int8)
    class_to_visual = {cluster_ids[0]: 0, cluster_ids[1]: 1}

    for pos, (_, row) in enumerate(slide_df.iterrows()):
        rr, cc = rows[pos] - rmin, cols[pos] - cmin
        image_grid[rr, cc] = 2 if bool(row["is_invasive_front"]) else class_to_visual[int(row["cluster_id"])]

    masked = np.ma.masked_where(image_grid < 0, image_grid)
    cmap = ListedColormap([CLUSTER_0_COLOR, CLUSTER_1_COLOR, FRONT_COLOR])
    cmap.set_bad(color="white", alpha=0.0)

    width_cells = max(1, cmax - cmin + 1)
    height_cells = max(1, rmax - rmin + 1)
    aspect = width_cells / height_cells
    fig_w = min(18.0, max(8.0, 10.0 * math.sqrt(aspect)))
    fig_h = min(18.0, max(8.0, 10.0 / math.sqrt(aspect)))

    # Each displayed grid cell is the Voronoi/decision cell around a sampled
    # patch center. This remains correct when patch_size != stride.
    x0 = cmin * stride + patch_size / 2.0 - stride / 2.0
    x1 = cmax * stride + patch_size / 2.0 + stride / 2.0
    y0 = rmin * stride + patch_size / 2.0 - stride / 2.0
    y1 = rmax * stride + patch_size / 2.0 + stride / 2.0

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.imshow(
        masked, origin="upper", interpolation="nearest", cmap=cmap, vmin=0, vmax=2,
        extent=[x0, x1, y1, y0], aspect="equal",
    )

    # Black: topology-refined tumor / external-non-tumor interface.
    for edge in refined_edges:
        ax.plot(
            [edge["ax"], edge["bx"]], [edge["ay"], edge["by"]],
            color=TUMOR_BOUNDARY_COLOR, linewidth=1.25, solid_capstyle="butt", zorder=5,
        )

    # Teal: inner limit of the tumor-side FRONT_UM band.
    for edge in front_inner_edges:
        ax.plot(
            [edge["ax"], edge["bx"]], [edge["ay"], edge["by"]],
            color=FRONT_INNER_BOUNDARY_COLOR, linewidth=1.15,
            solid_capstyle="butt", zorder=6,
        )

    def semantic_label(cluster_id: int) -> str:
        side = "Tumor-like" if cluster_id == tumor_cluster else "Non-tumor-like"
        return f"{side} (cluster {cluster_id})"

    handles = [
        LegendPatch(facecolor=CLUSTER_0_COLOR, edgecolor="none", label=semantic_label(cluster_ids[0])),
        LegendPatch(facecolor=CLUSTER_1_COLOR, edgecolor="none", label=semantic_label(cluster_ids[1])),
        LegendPatch(facecolor=FRONT_COLOR, edgecolor="none",
                    label=f"Tumor-side invasive front (<= {front_um:g} um)"),
        Line2D([0], [0], color=TUMOR_BOUNDARY_COLOR, linewidth=1.8, label="Refined tumor boundary"),
    ]
    if front_inner_edges:
        handles.append(
            Line2D([0], [0], color=FRONT_INNER_BOUNDARY_COLOR, linewidth=1.8,
                   label=f"Tumor-side {front_um:g} um inner boundary")
        )
    ax.legend(handles=handles, loc="best", frameon=True)

    slide_name = str(slide_df["slide_name"].iloc[0])
    ax.set_title(
        f"{slide_name}: tumor-side invasive front "
        f"(<= {front_um:g} um, patch={patch_size}, stride={stride})"
    )
    ax.set_xlabel("WSI level-0 x (pixels)")
    ax.set_ylabel("WSI level-0 y (pixels)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
