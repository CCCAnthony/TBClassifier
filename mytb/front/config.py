from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

PathLike = Union[str, Path]


@dataclass
class FrontConfig:
    method_dir: PathLike
    patch_root: PathLike
    manifest_path: Optional[PathLike] = None
    assignments: Optional[PathLike] = None
    output_dir: Optional[PathLike] = None
    annotation_root: Optional[PathLike] = None

    # Current project definition
    tumor_cluster: int = 1
    front_um: float = 500.0
    mpp_x: Optional[float] = None
    mpp_y: Optional[float] = None
    patch_size: int = 512
    stride: int = 512

    # QC / output
    min_tumor_component_patches: int = 1
    dpi: int = 300
    copy_patches: bool = True
    skip_missing_mpp: bool = True
    collect_only_tb: bool = False

    def normalize(self) -> "FrontConfig":
        self.method_dir = Path(self.method_dir)
        self.patch_root = Path(self.patch_root)
        if self.manifest_path is not None:
            self.manifest_path = Path(self.manifest_path)
        if self.assignments is not None:
            self.assignments = Path(self.assignments)
        if self.output_dir is not None:
            self.output_dir = Path(self.output_dir)
        if self.annotation_root is not None:
            self.annotation_root = Path(self.annotation_root)
        return self
