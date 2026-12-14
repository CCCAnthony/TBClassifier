from collections import deque
from typing import Dict, Iterable, List, Set, Tuple

import pandas as pd

Cell = Tuple[int, int]  # (column, row)


def neighbors4(cell: Cell) -> Iterable[Cell]:
    c, r = cell
    yield c - 1, r
    yield c + 1, r
    yield c, r - 1
    yield c, r + 1


def build_slide_grid(slide_df: pd.DataFrame, stride: int) -> Dict[Cell, int]:
    grid: Dict[Cell, int] = {}
    for idx, row in slide_df.iterrows():
        x = float(row["x_level0"])
        y = float(row["y_level0"])
        col = int(round(x / stride))
        rr = int(round(y / stride))

        if abs(x - col * stride) > 1e-3 or abs(y - rr * stride) > 1e-3:
            raise ValueError(
                f"Patch coordinate ({x}, {y}) is not aligned to stride={stride}."
            )

        cell = (col, rr)
        if cell in grid:
            raise ValueError(f"Duplicate patch grid cell {cell} in slide {row['slide_name']}")
        grid[cell] = int(idx)
    return grid


def connected_components(cells: Set[Cell]) -> List[Set[Cell]]:
    remaining = set(cells)
    components: List[Set[Cell]] = []

    while remaining:
        start = remaining.pop()
        comp = {start}
        q = deque([start])
        while q:
            cur = q.popleft()
            for nb in neighbors4(cur):
                if nb in remaining:
                    remaining.remove(nb)
                    comp.add(nb)
                    q.append(nb)
        components.append(comp)

    components.sort(key=len, reverse=True)
    return components


def outside_background_cells(tissue_cells: Set[Cell]) -> Set[Cell]:
    if not tissue_cells:
        return set()

    cols = [c for c, _ in tissue_cells]
    rows = [r for _, r in tissue_cells]
    cmin, cmax = min(cols) - 1, max(cols) + 1
    rmin, rmax = min(rows) - 1, max(rows) + 1

    def in_box(cell: Cell) -> bool:
        c, r = cell
        return cmin <= c <= cmax and rmin <= r <= rmax

    seeds = []
    for c in range(cmin, cmax + 1):
        seeds.extend([(c, rmin), (c, rmax)])
    for r in range(rmin, rmax + 1):
        seeds.extend([(cmin, r), (cmax, r)])

    outside: Set[Cell] = set()
    q = deque()
    for seed in seeds:
        if seed not in tissue_cells and seed not in outside:
            outside.add(seed)
            q.append(seed)

    while q:
        cur = q.popleft()
        for nb in neighbors4(cur):
            if in_box(nb) and nb not in tissue_cells and nb not in outside:
                outside.add(nb)
                q.append(nb)
    return outside


def classify_non_tumor_components(
    non_tumor_cells: Set[Cell],
    outside_bg: Set[Cell],
):
    rows = []
    external_cells: Set[Cell] = set()
    internal_cells: Set[Cell] = set()

    for comp_id, comp in enumerate(connected_components(non_tumor_cells), start=1):
        is_external = any(nb in outside_bg for cell in comp for nb in neighbors4(cell))
        (external_cells if is_external else internal_cells).update(comp)
        rows.append({
            "non_tumor_component_id": comp_id,
            "num_patches": len(comp),
            "is_external": bool(is_external),
            "is_internal_island": bool(not is_external),
        })
    return rows, external_cells, internal_cells


def classify_tumor_components(tumor_cells: Set[Cell], min_patches: int):
    rows = []
    valid_cells: Set[Cell] = set()
    cell_to_component: Dict[Cell, int] = {}

    for comp_id, comp in enumerate(connected_components(tumor_cells), start=1):
        is_valid = len(comp) >= min_patches
        if is_valid:
            valid_cells.update(comp)
        for cell in comp:
            cell_to_component[cell] = comp_id
        rows.append({
            "tumor_component_id": comp_id,
            "num_patches": len(comp),
            "is_valid_for_front": bool(is_valid),
        })
    return rows, valid_cells, cell_to_component
