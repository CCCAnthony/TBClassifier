import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader

from .. import get_encoder
from .extract_patch_features import (
    extract_patch_features_with_coords_from_dataloader
)


# ============================================================
# Configuration
# ============================================================

PATCH_ROOT = Path("data/patches")

OUTPUT_ROOT = Path("results/uni_features")

BATCH_SIZE = 64
NUM_WORKERS = 4


# ============================================================
# Dataset
# ============================================================

class WSIPatchDataset(Dataset):

    def __init__(self, patch_dir, transform):

        self.patch_dir = Path(patch_dir)
        self.transform = transform

        self.patch_paths = sorted(
            self.patch_dir.glob("*.png")
        )

        if len(self.patch_paths) == 0:
            raise RuntimeError(
                f"No PNG patches found in: {self.patch_dir}"
            )

    def __len__(self):
        return len(self.patch_paths)

    def __getitem__(self, index):

        patch_path = self.patch_paths[index]

        image = Image.open(
            patch_path
        ).convert("RGB")

        image = self.transform(image)

        # --------------------------------------------
        # Parse Level-0 coordinates from filename
        #
        # Example:
        # slide_name_x15360_y20480.png
        # --------------------------------------------

        match = re.search(
            r"_x(\d+)_y(\d+)$",
            patch_path.stem
        )

        if match is None:
            raise ValueError(
                f"Cannot parse coordinates from: "
                f"{patch_path.name}"
            )

        x = int(match.group(1))
        y = int(match.group(2))

        return (
            image,
            x,
            y,
            patch_path.name,
        )


# ============================================================
# Process one WSI
# ============================================================

def process_one_wsi(
    patch_dir,
    model,
    transform,
    device,
):

    slide_name = patch_dir.name

    print("=" * 70)
    print(f"Processing WSI: {slide_name}")
    print("=" * 70)

    dataset = WSIPatchDataset(
        patch_dir=patch_dir,
        transform=transform,
    )

    print(
        f"Number of patches: "
        f"{len(dataset)}"
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    # --------------------------------------------------------
    # Official UNI downstream feature extraction framework
    # --------------------------------------------------------

    asset_dict = (
        extract_patch_features_with_coords_from_dataloader(
            model=model,
            dataloader=loader,
        )
    )

    embeddings = asset_dict["embeddings"]
    coords = asset_dict["coords"]
    patch_names = asset_dict["patch_names"]

    print(
        f"Embedding shape: "
        f"{embeddings.shape}"
    )

    print(
        f"Coordinate shape: "
        f"{coords.shape}"
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        OUTPUT_ROOT /
        f"{slide_name}_UNI_features.pt"
    )

    torch.save(
        {
            "slide_name": slide_name,

            "encoder": "UNI",

            "embeddings": torch.from_numpy(
                embeddings
            ),

            "coords": torch.from_numpy(
                coords
            ),

            "patch_names": patch_names,
        },
        output_path,
    )

    print(
        f"Saved to: {output_path}"
    )


# ============================================================
# Main
# ============================================================

def main():

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(f"Device: {device}")

    # --------------------------------------------------------
    # Load official UNI encoder
    # --------------------------------------------------------

    model, transform = get_encoder(
        enc_name="uni",
        device=device,
    )

    model.eval()

    # --------------------------------------------------------
    # Every subfolder corresponds to one WSI
    # --------------------------------------------------------

    slide_dirs = sorted(
        [
            path
            for path in PATCH_ROOT.iterdir()
            if path.is_dir()
        ]
    )

    print(
        f"Found {len(slide_dirs)} WSI folders."
    )

    for patch_dir in slide_dirs:

        process_one_wsi(
            patch_dir=patch_dir,
            model=model,
            transform=transform,
            device=device,
        )

    print("\nAll WSIs completed.")


if __name__ == "__main__":
    main()