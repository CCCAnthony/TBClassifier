import json
import math
import shutil
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from .config import FrontConfig
from .geometry import (
    compute_front_distances,
    find_raw_cross_cluster_edges,
    find_refined_boundary_edges,
    find_tumor_front_inner_boundary_edges,
)
from .topology import (
    build_slide_grid,
    classify_non_tumor_components,
    classify_tumor_components,
    outside_background_cells,
)
from .visualization import draw_three_color_map_with_boundary


def _choose_assignments_csv(method_dir: Path, explicit: Optional[Path]) -> Path:
    if explicit is not None:
        if not explicit.exists():
            raise FileNotFoundError(f"Assignments CSV does not exist: {explicit}")
        return explicit

    for name in ("assignments_tumor_mapped.csv", "assignments.csv"):
        path = method_dir / name
        if path.exists():
            return path
    raise FileNotFoundError(f"No assignments CSV found under: {method_dir}")


def _validate(df: pd.DataFrame, cfg: FrontConfig) -> List[int]:
    required = {"slide_name", "x_level0", "y_level0", "cluster_id"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Assignments CSV is missing required columns: {missing}")
    if cfg.patch_size <= 0 or cfg.stride <= 0:
        raise ValueError("patch_size and stride must both be > 0.")
    if cfg.front_um <= 0:
        raise ValueError("front_um must be positive.")
    if cfg.min_tumor_component_patches < 1:
        raise ValueError("min_tumor_component_patches must be >= 1.")

    cluster_ids = sorted(pd.unique(df["cluster_id"].astype(int)).tolist())
    if len(cluster_ids) != 2:
        raise ValueError(f"Exactly two clusters are required; found {cluster_ids}.")
    if cfg.tumor_cluster not in cluster_ids:
        raise ValueError(f"tumor_cluster={cfg.tumor_cluster} not in {cluster_ids}.")
    return cluster_ids


def _safe_name(name: str) -> str:
    for ch in '<>:"/\\|?*':
        name = str(name).replace(ch, "_")
    return name


def _load_mpp_map(manifest_path: Path) -> dict:
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    mpp_df = pd.read_csv(manifest_path, dtype={"slide_name": str})
    if not {"slide_name", "mpp_x", "mpp_y"}.issubset(mpp_df.columns):
        raise ValueError(f"Manifest missing slide_name/mpp_x/mpp_y columns: {manifest_path}")
    mpp_map = {}
    for slide, mpx, mpy in zip(
        mpp_df["slide_name"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True),
        mpp_df["mpp_x"],
        mpp_df["mpp_y"],
    ):
        mpp_map[slide] = (float(mpx), float(mpy))
    return mpp_map


def _resolve_patch_file(
    patch_root: Path,
    slide_name: str,
    patch_name,
    x: int,
    y: int,
) -> Optional[Path]:
    slide_dir = patch_root / slide_name
    candidates = []

    if patch_name is not None and str(patch_name).strip() and str(patch_name).lower() != "nan":
        raw_name = Path(str(patch_name)).name
        candidates += [slide_dir / raw_name, patch_root / raw_name]
        if Path(raw_name).suffix == "":
            candidates += [slide_dir / f"{raw_name}.png", patch_root / f"{raw_name}.png"]

    stem = f"{slide_name}_x{x}_y{y}"
    for suffix in (".png", ".jpg", ".jpeg", ".tif", ".tiff"):
        candidates += [slide_dir / f"{stem}{suffix}", patch_root / f"{stem}{suffix}"]

    seen = set()
    for path in candidates:
        key = str(path)
        if key not in seen and path.is_file():
            return path
        seen.add(key)
    return None


def _write_boundary_geojson(
    out_path: Path,
    slide_name: str,
    refined_edges: List[dict],
    front_inner_edges: List[dict],
    front_um: float,
) -> None:
    """Write tumor boundary and tumor-side invasive-front inner boundary.

    Coordinates are WSI level-0 pixels. Each grid segment is saved as a
    LineString feature so the file can be imported directly into QuPath.
    """
    features = []

    for edge_id, edge in enumerate(refined_edges, start=1):
        features.append({
            "type": "Feature",
            "geometry": {
                "type": "LineString",
                "coordinates": [
                    [float(edge["ax"]), float(edge["ay"])],
                    [float(edge["bx"]), float(edge["by"])],
                ],
            },
            "properties": {
                "objectType": "annotation",
                "name": "Refined Tumor Boundary",
                "boundary_type": "refined_tumor_boundary",
                "edge_id": int(edge_id),
                "coordinate_system": "WSI level-0 pixels",
                "classification": {
                    "name": "Refined Tumor Boundary",
                    "color": [0, 0, 0],
                },
            },
        })

    front_name = f"Tumor-side Invasive Front {front_um:g}um Inner Boundary"
    for edge_id, edge in enumerate(front_inner_edges, start=1):
        features.append({
            "type": "Feature",
            "geometry": {
                "type": "LineString",
                "coordinates": [
                    [float(edge["ax"]), float(edge["ay"])],
                    [float(edge["bx"]), float(edge["by"])],
                ],
            },
            "properties": {
                "objectType": "annotation",
                "name": front_name,
                "boundary_type": "tumor_side_front_inner_boundary",
                "edge_id": int(edge_id),
                "front_um": float(front_um),
                "coordinate_system": "WSI level-0 pixels",
                "classification": {
                    "name": front_name,
                    "color": [0, 166, 166],
                },
            },
        })

    payload = {
        "type": "FeatureCollection",
        "name": str(slide_name),
        "features": features,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _bbox_of_geom(geom: dict):
    typ = geom.get("type")
    if typ == "Polygon":
        coords = [p for ring in geom["coordinates"] for p in ring]
    elif typ == "MultiPolygon":
        coords = [p for poly in geom["coordinates"] for ring in poly for p in ring]
    else:
        return None
    if not coords:
        return None
    xs = [float(v[0]) for v in coords]
    ys = [float(v[1]) for v in coords]
    return min(xs), min(ys), max(xs), max(ys)


def _load_tb_boxes_geojson(path: Path) -> list:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    boxes = []
    for feature in data.get("features", []):
        props = feature.get("properties") or {}
        cat = props.get("classification") or {}
        label = cat.get("name", "") if isinstance(cat, dict) else str(cat)
        if label.casefold().strip() != "tumor bud":
            continue
        box = _bbox_of_geom(feature.get("geometry") or {})
        if box and box[2] > box[0] and box[3] > box[1]:
            boxes.append(box)
    return boxes


def _patch_has_tb(x: int, y: int, patch_size: int, boxes: list) -> bool:
    for (bx0, by0, bx1, by1) in boxes:
        if bx1 > x and bx0 < x + patch_size and by1 > y and by0 < y + patch_size:
            return True
    return False


def _filter_tb_patches(front_df, annotation_root: Path, patch_size: int):
    ann_cache: dict[str, list] = {}
    keep = []
    for idx, row in front_df.iterrows():
        slide = str(row["slide_name"])
        if slide not in ann_cache:
            gf = annotation_root / f"{slide}.geojson"
            ann_cache[slide] = _load_tb_boxes_geojson(gf) if gf.exists() else []
        if _patch_has_tb(int(float(row["x_level0"])), int(float(row["y_level0"])), patch_size, ann_cache[slide]):
            keep.append(idx)
    return front_df.loc[keep].copy()


def run_invasive_front(config: FrontConfig) -> Path:
    cfg = config.normalize()
    method_dir, patch_root = cfg.method_dir, cfg.patch_root
    if not method_dir.exists():
        raise FileNotFoundError(f"method_dir does not exist: {method_dir}")
    if not patch_root.exists():
        raise FileNotFoundError(f"patch_root does not exist: {patch_root}")

    mpp_map = _load_mpp_map(cfg.manifest_path) if cfg.manifest_path is not None else {}

    assignments_path = _choose_assignments_csv(method_dir, cfg.assignments)
    df = pd.read_csv(assignments_path)
    cluster_ids = _validate(df, cfg)
    tumor_cluster = int(cfg.tumor_cluster)
    non_tumor_cluster = cluster_ids[0] if cluster_ids[1] == tumor_cluster else cluster_ids[1]

    df = df.copy()
    df["slide_name"] = df["slide_name"].astype(str)
    df["x_level0"] = np.rint(df["x_level0"].astype(float)).astype(np.int64)
    df["y_level0"] = np.rint(df["y_level0"].astype(float)).astype(np.int64)
    df["cluster_id"] = df["cluster_id"].astype(int)
    df["predicted_tumor"] = (df["cluster_id"] == tumor_cluster).astype(np.int8)
    df["semantic_side"] = np.where(df["predicted_tumor"] == 1, "tumor_like", "non_tumor_like")

    if cfg.output_dir is None:
        tag = f"{cfg.front_um:g}".replace(".", "p")
        output_dir = method_dir / f"invasive_front_refined_{tag}um"
    else:
        output_dir = cfg.output_dir

    vis_dir = output_dir / "visualizations_three_color_with_boundary"
    geojson_dir = output_dir / "boundary_geojson"
    collected_root = output_dir / "collected_patches"
    output_dir.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)
    geojson_dir.mkdir(parents=True, exist_ok=True)
    if cfg.copy_patches:
        collected_root.mkdir(parents=True, exist_ok=True)

    df["distance_to_refined_boundary_um"] = np.inf
    df["is_invasive_front"] = False
    df["non_tumor_topology"] = "not_applicable"
    df.loc[df["cluster_id"] == non_tumor_cluster, "non_tumor_topology"] = "unclassified"
    df["tumor_component_id"] = np.nan
    df["tumor_component_valid_for_front"] = False
    df["front_selection_role"] = "not_selected"

    raw_edge_rows = []
    refined_edge_rows = []
    front_inner_edge_rows = []
    tumor_component_rows, non_tumor_component_rows = [], []
    slide_summary_rows = []

    slides = sorted(df["slide_name"].unique().tolist())
    skipped_slides = []
    print(f"Assignments: {assignments_path}")
    print(f"Slides: {len(slides)}")
    print(f"Tumor-like cluster: {tumor_cluster}; non-tumor-like cluster: {non_tumor_cluster}")
    overlap_px = max(0, int(cfg.patch_size) - int(cfg.stride))
    overlap_fraction = overlap_px / float(cfg.patch_size)
    print(
        f"Patch geometry: size={cfg.patch_size}, stride={cfg.stride}, "
        f"overlap={overlap_px}px ({overlap_fraction:.1%})"
    )

    # A single isolated tumor-like patch must never generate an invasive-front boundary.
    # Keep a larger user-defined threshold if one was configured.
    effective_min_tumor_patches = max(2, int(cfg.min_tumor_component_patches))

    print(
        f"Front definition: valid tumor-like patch centers within <= "
        f"{cfg.front_um:g} um of the refined tumor boundary"
    )
    print(
        f"Minimum tumor component used for front generation: "
        f"{effective_min_tumor_patches} patch(es)"
    )

    for slide_i, slide_name in enumerate(slides, start=1):
        if cfg.manifest_path is not None:
            if slide_name not in mpp_map:
                if cfg.skip_missing_mpp:
                    print(f"[skip] {slide_name}: no MPP entry in manifest; skipped.", flush=True)
                    skipped_slides.append(slide_name)
                    continue
                raise KeyError(f"No MPP entry in manifest for slide {slide_name}")
            slide_mpp_x, slide_mpp_y = mpp_map[slide_name]
        else:
            if cfg.mpp_x is None or cfg.mpp_y is None:
                raise ValueError("Either manifest_path or global mpp_x/mpp_y is required.")
            slide_mpp_x, slide_mpp_y = float(cfg.mpp_x), float(cfg.mpp_y)

        slide_indices = df.index[df["slide_name"] == slide_name].tolist()
        slide_df = df.loc[slide_indices].copy()
        grid = build_slide_grid(slide_df, cfg.stride)
        labels = slide_df["cluster_id"].astype(int).to_dict()

        tissue_cells = set(grid.keys())
        tumor_cells = {cell for cell, idx in grid.items() if int(labels[idx]) == tumor_cluster}
        non_tumor_cells = {cell for cell, idx in grid.items() if int(labels[idx]) == non_tumor_cluster}

        outside_bg = outside_background_cells(tissue_cells)
        nt_rows, external_nt_cells, internal_nt_cells = classify_non_tumor_components(non_tumor_cells, outside_bg)
        t_rows, valid_tumor_cells, cell_to_tumor_component = classify_tumor_components(
            tumor_cells, effective_min_tumor_patches
        )

        for row in nt_rows:
            row["slide_name"] = slide_name
            non_tumor_component_rows.append(row)
        for row in t_rows:
            row["slide_name"] = slide_name
            tumor_component_rows.append(row)

        for cell in external_nt_cells:
            df.at[grid[cell], "non_tumor_topology"] = "external"
        for cell in internal_nt_cells:
            df.at[grid[cell], "non_tumor_topology"] = "internal_island"
        for cell, comp_id in cell_to_tumor_component.items():
            idx = grid[cell]
            df.at[idx, "tumor_component_id"] = int(comp_id)
            df.at[idx, "tumor_component_valid_for_front"] = bool(cell in valid_tumor_cells)

        raw_edges = find_raw_cross_cluster_edges(slide_df, grid, cfg.patch_size, cfg.stride)
        refined_edges = find_refined_boundary_edges(
            grid, valid_tumor_cells, external_nt_cells, cell_to_tumor_component, cfg.patch_size, cfg.stride
        )
        distances = compute_front_distances(
            slide_df, grid, refined_edges,
            cfg.patch_size, cfg.stride, cfg.front_um, slide_mpp_x, slide_mpp_y,
        )

        # Final invasive-front selection:
        #   - The black refined boundary is the tumor / external-non-tumor interface.
        #   - The invasive-front band is defined ONLY on the tumor side.
        #   - A patch is selected when it belongs to a valid tumor component and
        #     its patch-center distance to the refined tumor boundary is <= FRONT_UM.
        #   - Non-tumor-like patches are never included in the final front band.
        valid_tumor_indices = {int(grid[cell]) for cell in valid_tumor_cells}

        for idx, d_um in distances.items():
            df.at[idx, "distance_to_refined_boundary_um"] = d_um
            if (
                int(idx) in valid_tumor_indices
                and math.isfinite(d_um)
                and d_um <= cfg.front_um + 1e-9
            ):
                df.at[idx, "is_invasive_front"] = True
                df.at[idx, "front_selection_role"] = "tumor_within_front_um"

        tumor_front_cells = {
            cell
            for cell in valid_tumor_cells
            if (
                math.isfinite(distances.get(int(grid[cell]), math.inf))
                and distances[int(grid[cell])] <= cfg.front_um + 1e-9
            )
        }

        front_inner_edges = find_tumor_front_inner_boundary_edges(
            grid=grid,
            tumor_front_cells=tumor_front_cells,
            valid_tumor_cells=valid_tumor_cells,
            patch_size=cfg.patch_size,
            stride=cfg.stride,
        )

        for edge_id, edge in enumerate(raw_edges, start=1):
            raw_edge_rows.append({"slide_name": slide_name, "raw_boundary_edge_id": edge_id, **edge})
        for edge_id, edge in enumerate(refined_edges, start=1):
            refined_edge_rows.append({"slide_name": slide_name, "refined_boundary_edge_id": edge_id, **edge})
        for edge_id, edge in enumerate(front_inner_edges, start=1):
            front_inner_edge_rows.append({
                "slide_name": slide_name,
                "front_inner_boundary_edge_id": edge_id,
                "front_um": float(cfg.front_um),
                **edge,
            })

        updated_slide_df = df.loc[slide_indices].copy()
        draw_three_color_map_with_boundary(
            updated_slide_df, cluster_ids, tumor_cluster, refined_edges, front_inner_edges,
            cfg.patch_size, cfg.stride,
            vis_dir / f"{_safe_name(slide_name)}.png", cfg.front_um, cfg.dpi,
        )
        _write_boundary_geojson(
            geojson_dir / f"{_safe_name(slide_name)}.geojson",
            slide_name, refined_edges, front_inner_edges, cfg.front_um,
        )

        front_count = int(updated_slide_df["is_invasive_front"].sum())
        slide_summary_rows.append({
            "slide_name": slide_name,
            "num_patches": len(updated_slide_df),
            "tumor_like_patches": len(tumor_cells),
            "non_tumor_like_patches": len(non_tumor_cells),
            "external_non_tumor_patches": len(external_nt_cells),
            "internal_non_tumor_island_patches": len(internal_nt_cells),
            "num_tumor_components": len(t_rows),
            "valid_tumor_component_patches": len(valid_tumor_cells),
            "excluded_small_tumor_component_patches": len(tumor_cells) - len(valid_tumor_cells),
            "raw_cross_cluster_boundary_edges": len(raw_edges),
            "refined_tumor_boundary_edges": len(refined_edges),
            "tumor_side_front_inner_boundary_edges": len(front_inner_edges),
            "removed_internal_or_filtered_boundary_edges": len(raw_edges) - len(refined_edges),
            "num_invasive_front_patches": front_count,
            "front_tumor_side_count": int(((updated_slide_df["is_invasive_front"]) & (updated_slide_df["cluster_id"] == tumor_cluster)).sum()),
            "front_non_tumor_side_count": int(((updated_slide_df["is_invasive_front"]) & (updated_slide_df["cluster_id"] == non_tumor_cluster)).sum()),
            "front_fraction_of_all_saved_patches": front_count / len(updated_slide_df) if len(updated_slide_df) else 0.0,
        })
        print(
            f"[{slide_i}/{len(slides)}] {slide_name}: raw_edges={len(raw_edges)}, "
            f"refined_tumor_edges={len(refined_edges)}, "
            f"front_inner_edges={len(front_inner_edges)}, front_patches={front_count}"
        )

    if skipped_slides:
        pd.DataFrame({"slide_name": skipped_slides}).to_csv(
            output_dir / "skipped_slides_missing_mpp.csv", index=False
        )

    df["distance_to_refined_boundary_um"] = df["distance_to_refined_boundary_um"].replace([np.inf, -np.inf], np.nan)
    front_df = df[df["is_invasive_front"]].copy()
    front_df["source_patch_path"] = ""
    front_df["collected_patch_path"] = ""

    collect_df = front_df
    if cfg.collect_only_tb:
        if cfg.annotation_root is None:
            raise ValueError("collect_only_tb=True requires annotation_root")
        collect_df = _filter_tb_patches(front_df, cfg.annotation_root, cfg.patch_size)

    missing_rows = []
    tb_metadata_rows = []

    if cfg.copy_patches:
        for idx, row in collect_df.iterrows():
            slide_name = str(row["slide_name"])
            x, y = int(row["x_level0"]), int(row["y_level0"])
            patch_name = row["patch_name"] if "patch_name" in collect_df.columns else None
            src = _resolve_patch_file(patch_root, slide_name, patch_name, x, y)
            if src is None:
                missing_rows.append({"slide_name": slide_name, "patch_name": patch_name, "x_level0": x, "y_level0": y})
                continue
            slide_out = collected_root / _safe_name(slide_name)
            slide_out.mkdir(parents=True, exist_ok=True)
            dst = slide_out / src.name
            shutil.copy2(src, dst)
            front_df.at[idx, "source_patch_path"] = str(src)
            front_df.at[idx, "collected_patch_path"] = str(dst)

            # TBDetector-compatible metadata.
            # patch_id uses the actual copied image stem so bbox_annotation.py
            # can resolve the corresponding image without changing its geometry code.
            tb_metadata_rows.append({
                "slide_id": slide_name,
                "patch_id": src.stem,
                "x_level0": x,
                "y_level0": y,
                "patch_width_level0": int(cfg.patch_size),
                "patch_height_level0": int(cfg.patch_size),
            })

    df.to_csv(output_dir / "assignments_with_refined_invasive_front.csv", index=False)
    front_df.to_csv(output_dir / "invasive_front_patches.csv", index=False)
    if cfg.collect_only_tb:
        collect_df.to_csv(output_dir / "invasive_front_patches_tb_only.csv", index=False)
    pd.DataFrame(
        tb_metadata_rows,
        columns=[
            "slide_id",
            "patch_id",
            "x_level0",
            "y_level0",
            "patch_width_level0",
            "patch_height_level0",
        ],
    ).to_csv(output_dir / "patch_metadata.csv", index=False)
    pd.DataFrame(raw_edge_rows).to_csv(output_dir / "raw_cross_cluster_boundary_edges.csv", index=False)
    pd.DataFrame(refined_edge_rows).to_csv(output_dir / "refined_tumor_boundary_edges.csv", index=False)
    # Backward-compatible alias: these coordinates are the refined tumor boundary.
    pd.DataFrame(refined_edge_rows).to_csv(output_dir / "refined_invasive_boundary_edges.csv", index=False)
    pd.DataFrame(front_inner_edge_rows).to_csv(
        output_dir / "tumor_side_invasive_front_inner_boundary_edges.csv", index=False
    )

    pd.DataFrame(tumor_component_rows).to_csv(output_dir / "tumor_components.csv", index=False)
    pd.DataFrame(non_tumor_component_rows).to_csv(output_dir / "non_tumor_components.csv", index=False)
    pd.DataFrame(slide_summary_rows).to_csv(output_dir / "slide_summary.csv", index=False)
    if missing_rows:
        pd.DataFrame(missing_rows).to_csv(output_dir / "missing_patch_files.csv", index=False)

    with open(output_dir / "front_definition.txt", "w", encoding="utf-8") as f:
        f.write("Topology-refined tumor-side invasive-front definition\n")
        f.write("=====================================================\n")
        f.write(f"Tumor-like cluster: {tumor_cluster}\n")
        f.write(f"Non-tumor-like cluster: {non_tumor_cluster}\n")
        f.write("Raw cluster labels are never modified.\n")
        f.write("Refined tumor boundary: interface between valid tumor-like components and external non-tumor-like tissue.\n")
        f.write("Internal non-tumor islands do not create the refined tumor boundary.\n")
        f.write("Missing/background cells do not create the refined tumor boundary.\n")
        f.write(
            f"Tumor-side invasive front: valid tumor-like patch centers within <= {cfg.front_um:g} um "
            "of the refined tumor boundary.\n"
        )
        f.write("Non-tumor-like patches are NOT included in the final invasive-front region.\n")
        f.write("The tumor-side FRONT_UM inner boundary is saved to CSV and per-slide GeoJSON.\n")
        f.write("A single isolated tumor-like patch cannot generate a refined tumor boundary.\n")
        f.write("MPP: read per slide from manifest.csv; no global hard-coded default.\n")
        f.write(f"Patch size / stride: {cfg.patch_size} / {cfg.stride} pixels\n")
        f.write(f"Minimum tumor component used for front generation: {effective_min_tumor_patches} patch(es)\n")
        f.write(f"Selected front patches: {int(df['is_invasive_front'].sum())}\n")

    print(f"\nCompleted. Output: {output_dir}")
    return output_dir
