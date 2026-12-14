# TBClassifier

**Invasive-front localization and nucleus-guided tumor budding region retrieval in H&E whole-slide images**

**Author:** ZENG, Zhenhua · Guangzhou Medical University  
**Model weights:** [Hugging Face — CarmeloAnthony/TBClassifier](https://huggingface.co/CarmeloAnthony/TBClassifier/tree/main)

![TBClassifier pipeline](img/pipeline.png)

## Overview

TBClassifier is a two-stage research framework for identifying the invasive tumor front and highlighting regions with a high likelihood of tumor budding (TB) in histopathology images. Unlike conventional object detectors, which aim to regress a precise bounding box for each bud, this project prioritizes **suspicious-region retrieval**: the system provides a spatial probability/score map to help pathologists focus their attention on candidate regions. Manual bounding boxes are used for research supervision and overlap-based evaluation, rather than as the direct output of a bounding-box regression network.

This repository preserves the supplied v21/v21_b Swin-L implementation and the original UNI–SCAN invasive-front workflow. It also includes earlier frozen-feature and DETR-family experiments, which are not required for the primary classifier.

## Clinical motivation

Tumor buds are isolated tumor cells or small clusters of up to four tumor cells, commonly observed at the invasive front of colorectal carcinoma. They are a morphological correlate of epithelial–mesenchymal transition and an established adverse prognostic feature associated with lymph node metastasis, recurrence, and survival. The International Tumor Budding Consensus Conference (ITBCC) defines Bd1 (0–4), Bd2 (5–9), and Bd3 (≥10) buds in a standardized 0.785 mm² hotspot. Budding grade can inform risk stratification and treatment discussions alongside other clinical and pathological factors; it does not independently determine treatment.

Manual identification is time-consuming, and interobserver variation can be substantial. Small object size, sparse positives, class imbalance, limited annotation volume, and marked interpatient morphological heterogeneity make precise automated detection difficult. In the author's earlier experiments, conventional YOLO-family detectors often achieved precision around 0.2 despite reasonable recall. The supplied project description reports approximately 2,855 patches and 3,000 annotated boxes; these are historical estimates, not independently audited dataset counts. The reported median bud size of approximately 106 pixels at 40× is not further specified in the supplied files, so it is not interpreted as an area or linear dimension here.

Rather than introducing a more elaborate box-regression architecture, TBClassifier uses nucleus-guided local representations and spatial score aggregation to retrieve clinically relevant areas for review. This is a research prototype, not a validated diagnostic system or a replacement for manual ITBCC assessment.

## Method

### Stage 1 — Invasive-front localization

1. **WSI tiling.** Extract 512 × 512 level-0 RGB patches at stride 512 from SVS files, filter low-tissue tiles, and retain slide-level microns per pixel (MPP) and patch coordinates. The acquisition magnification is not forced to 40× by the tiler.
2. **Frozen UNI feature extraction.** Encode each patch using the UNI ViT-L/16 foundation model to obtain a 1,024-dimensional embedding.
3. **SCAN clustering.** L2-normalize embeddings, mine cosine nearest neighbors, and train a two-output SCAN-style linear clustering head using neighbor consistency and entropy regularization. K-means initialization and high-confidence self-label refinement are available.
4. **Semantic mapping.** The two cluster IDs are arbitrary; inspect their spatial and histological patterns before assigning the tumor cluster. The code does not automatically establish which cluster represents tumor.
5. **Topological refinement.** Map cluster assignments onto the original patch grid, identify external non-tumor components and valid tumor components, refine the tumor–non-tumor interface, and extract a 500 µm band on the tumor side using each slide's MPP. The result is a computational approximation of the invasive front, not a manually verified histological boundary.

<p align="center">
  <img src="img/24013755.png" width="32%" alt="Invasive front example 1" />
  <img src="img/24014169.png" width="32%" alt="Invasive front example 2" />
  <img src="img/24014677.png" width="32%" alt="Invasive front example 3" />
</p>

*Supplied invasive-front examples: tumor, non-tumor and the orange tumor-side front band. See the legends in the original figures.*

### Stage 2 — Nucleus-guided budding classification

- **Nuclear instance segmentation:** HoVer-Net (fast PanNuke model) processes overlapping 256 × 256 subtiles of each 512 × 512 patch, at stride 128. Nuclear instances are deduplicated using quantized center coordinates.
- **Context construction:** An elliptical dilation operation expands each instance mask (configured radius 24 in input-coordinate units), and the earlier extraction path derives a fixed-size context box from the dilated region. The v21 Swin training/inference path reuses cached nucleus centers and extracts fixed 128 × 128 rectangular crops. It does not directly multiply the crop by the mask or pass the binary mask into Swin. Images are transformed into four channels (normalized RGB plus hematoxylin) by Macenko normalization and H&E deconvolution.
- **Swin representation:** The default v21 backbone is Swin-L (`swin_large_patch4_window7_224`), configured for native 128 × 128 four-channel input. Global spatial pooling produces the region embedding.
- **Binary classification:** A linear projection produces a 256-dimensional representation, followed by an MLP (linear–GELU–linear) giving a single logit. Training uses weighted binary cross-entropy (positive weight 10) and the supplied supervised contrastive-style objective. The implementation does **not** contain an additional standalone Transformer classifier after Swin; Swin itself is the Transformer backbone.
- **Spatial refinement:** Sigmoid scores are reweighted by the average neighboring score within a 40-pixel radius in each patch. Overlapping region scores are averaged into a display heatmap; high scores indicate regions worth reviewing, not calibrated clinical probabilities.

For a projected embedding \(z_i\), training uses the supplied implementation of a positive-pair contrastive objective combined with weighted BCE:

```text
L = weighted_BCE(logits, y) + 0.5 * contrastive_loss(z, y)
```

A training nucleus is labeled positive if its cached center falls inside any manual TB box. This is weak region-level supervision, not individual nucleus-level expert annotation.

<p align="center">
  <img src="img/0original_patch.png" width="46%" alt="H&E patch with manual tumor bud boxes" />
  <img src="img/0region_heatmap.png" width="46%" alt="Spatial tumor budding heatmap" />
</p>

*Left: original H&E patch with manual boxes. Right: the supplied nucleus-guided heatmap over the same patch. The original figure title says Swin-B; it is retained as a historical illustration, not relabeled as Swin-L output.*

<p align="center"><img src="img/24014677_x22528_y46592.png.png" width="52%" alt="Example candidate-region heatmap with boxes" /></p>

*Additional supplied example of localized high-score regions and box overlays.*

### Region retrieval and evaluation

The primary task is to rank suspicious regions rather than regress precise object boundaries. The release adds an explicit region evaluator (`tbclassifier/region_eval.py`):

1. Aggregate spatially refined nucleus scores on a pixel grid and apply Gaussian smoothing (sigma = 20 px).
2. Threshold the density map relative to its maximum (default 0.5), extract connected components, and derive their bounding rectangles.
3. Rank candidates by peak density and greedily match them to unmatched manual boxes at IoU ≥ 0.1. A manual object can be matched at most once.
4. Report candidate precision, recall, F1 and top-1/top-3 hit rate. All records in the selected split contribute to false positives and false negatives; top-k hit rates use annotated positive patches as their denominator.

The Gaussian candidate map is distinct from the rectangular region-averaged display heatmap. The deliberately permissive IoU threshold measures approximate localization, not conventional high-IoU object-detection performance. The historical README referred to `_region_eval_core`, which was not included in the uploaded code. The new evaluator is therefore an explicitly documented replacement protocol; its numbers should not be assumed identical to the supplied historical figures.

## Historical results

The following numbers are transcribed from the original v21 README, not recalculated in this release. The original figures are retained without alteration. The exact original split manifest and evaluation scripts were not supplied.

| Metric | Validation | Test |
|:--|--:|--:|
| Nucleus AUROC | 0.826 | 0.809 |
| Nucleus average precision | 0.385 | 0.310 |
| Region precision | 0.251 | 0.209 |
| Region recall | 0.665 | 0.654 |
| Region hit@1 | 0.651 | 0.574 |

The original README also reports validation/test precision, recall and F1 at the F1 threshold as `0.414/0.360`, `0.415/0.344`, and `0.415/0.352`, respectively. See [the historical results note](docs/original_results.md).

The source also reports slide-level Spearman correlation of 0.800 and quadratic-weighted Bd kappa of 0.694. The original slide scoring aggregates scores over slides and may include training slides in the reported correlation and kappa. These are exploratory measures, not independently held-out clinical grading results.

<p align="center">
  <img src="img/hit_bar.png" width="46%" alt="Historical top-k hit rates" />
  <img src="img/region_confusion.png" width="46%" alt="Historical candidate confusion counts" />
</p>

*Historical region evaluation at IoU ≥ 0.1. The supplied confusion figure reports 170 matched candidates, 644 false positives and 90 missed annotations. The zero true-negative entry is not a measured background true-negative count.*

<p align="center"><img src="img/train_loss.png" width="55%" alt="Historical training loss curve" /></p>

*Supplied training curves for total, classification and contrastive loss.*

## Installation

Use a fresh Python 3.10 or 3.11 environment. The Swin and HoVer-Net paths assume a CUDA-enabled GPU. The following dependency ranges are a starting point, not a fully validated environment lockfile. Install a compatible CUDA build of PyTorch and torchvision following the [official PyTorch installation instructions](https://pytorch.org/get-started/locally/), then install the project dependencies.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# Install the CUDA-enabled torch and torchvision pair first.
python -m pip install -r requirements.txt
```

OpenSlide also requires a working native OpenSlide library. If `openslide-bin` is not supported on the target platform, install the native library separately as described in the [OpenSlide documentation](https://openslide.org/download/). Legacy DETR and HoVer-Net training scripts may need their own upstream dependencies; the main workflow uses the vendored HoVer-Net inference modules only.

## Checkpoints

The [Hugging Face repository](https://huggingface.co/CarmeloAnthony/TBClassifier/tree/main) contains the following four checkpoint files at the time of packaging:

| Hugging Face filename | Local destination | Purpose |
|:--|:--|:--|
| `pytorch_model.bin` | `weights/uni/pytorch_model.bin` | Frozen UNI encoder |
| `hovernet_fast_pannuke_type_tf2pytorch.tar` | `weights/hovernet_fast_pannuke_type_tf2pytorch.tar` | Nuclear instance segmentation |
| `best_checkpoint.pth` | `weights/best_checkpoint.pth` | Supplied trained classifier checkpoint; architecture must match |
| `swin_base_patch4_window7_224.pth` | `weights/swin_base_patch4_window7_224.pth` | Optional Swin-B initialization |

```bash
python scripts/download_weights.py uni hovernet classifier
# Optional: python scripts/download_weights.py swin-base
# Download all four: python scripts/download_weights.py all
```

The original v21 configuration expects `swin_large_patch4_window7_224_22k.pth`, which is **not** listed in the linked repository. Obtain the matching Swin-L initialization separately for fresh v21 training, or use the complete classifier checkpoint for inference. Do not substitute Swin-B weights into a Swin-L model. A trained SCAN `model.pt` is also absent from the linked repository; train SCAN locally or supply a compatible saved checkpoint. The uploaded archive contains no model weights. Checkpoint tensors were not downloaded or inspected during packaging; verify architecture compatibility when loading. Only load trusted checkpoints because PyTorch pickle-based files can execute code during deserialization. Upstream model access and redistribution terms remain applicable.

## Data and configuration

Run commands from the repository root. All default paths are relative to `config.yaml` and can be edited for local data. The original archive supplied no SVS files, annotation GeoJSONs, records manifest, nucleus caches or Bd workbook. Do not upload identifiable clinical data to a public repository.

```text
TBClassifier/
├── config.yaml                 # Shared path and model configuration
├── main.py                     # Convenience entry point for TB classification
├── mytb/                       # UNI–SCAN, front geometry and earlier DETR experiments
├── tbclassifier/               # HoVer-Net wrapper, Swin, training, evaluation and heatmaps
├── hover_net-master/           # Vendored upstream HoVer-Net
├── img/                        # Pipeline and supplied example figures
├── scripts/                    # Checkpoint downloads and pipeline figure generation
├── tests/                      # Lightweight synthetic smoke tests
├── data/                       # Local WSI, patches and records (not tracked)
├── tb_bbox_annotation/         # Local annotation GeoJSONs (not tracked)
├── weights/                    # Local model files (not tracked)
├── results/                    # UNI features, clustering and front outputs
└── runs/                       # Nucleus cache, checkpoints and classifier outputs
```

Expected input data:

- `data/wsi/<slide_id>.svs`: H&E whole-slide images with MPP metadata.
- `tb_bbox_annotation/<slide_id>.geojson`: QuPath-style FeatureCollection with Polygon/MultiPolygon features and `properties.classification.name` equal to `Tumor Bud` (case-insensitive). Coordinates must be in slide level-0 pixels. Missing per-slide annotations are treated as empty by the legacy record builder, so ensure all included slides are fully annotated or explicitly exclude unlabeled cases before building records.
- `data/tb_det_dataset/records.csv`: generated by `det-build`, or supplied manually with `slide_id`, `patch_name`, `image_path`, `x0`, `y0`, `boxes`, `n_boxes`, `split`. `boxes` is a JSON list of patch-local `[x, y, width, height]` boxes; `split` is `train`, `val`, or `test`. `patch_name` must be globally unique. Slide IDs and paths must correspond to actual image files.
- Optional `data.bd_xlsx`: private workbook containing the legacy Chinese columns `病理号`, `肿瘤出芽`, and `每0.785mm²出芽数`. Leave it `null` to omit slide-grade statistics.

The record builder splits by **slide ID** (default 80/10/10); it is patient-independent only if each patient corresponds to one slide or patient grouping is enforced externally. For an existing dataset, retain the original split manifest; do not regenerate a different split when evaluating a pretrained classifier. The restored SCAN and tiling settings are suggested defaults because the original front configuration was missing. For a prospective or strict held-out experiment, fit SCAN on development slides and reuse its checkpoint for held-out slides rather than fitting it on the entire cohort.

## Usage

### 1. Localize the invasive front

```bash
python -m mytb.cli tile
python -m mytb.cli features
python -m mytb.cli cluster
```

Inspect `results/scan/visualizations/` and `results/scan/assignments.csv`. Set `TUMOR_CLUSTER` to the cluster ID (0 or 1) verified by inspection; the commands below show 1 solely as an example.

```bash
python -m mytb.cli remap --tumor-cluster 1
python -m mytb.cli front
```

To reuse a SCAN checkpoint instead of fitting a new head:

```bash
python -m mytb.cli cluster --model-path /path/to/model.pt
python -m mytb.cli remap --tumor-cluster 1
python -m mytb.cli front
```

Important outputs include `results/scan/model.pt`, `assignments.csv`, and `invasive_front_refined_500um/invasive_front_patches.csv`, `collected_patches/`, per-slide front visualizations, and boundary-edge CSVs.

### 2. Prepare nucleus metadata and region crops

```bash
python -m mytb.cli det-build
python -m tbclassifier.main masks --n 20 --split val
python -m tbclassifier.main prepare-nuclei
```

`prepare-nuclei` generates `runs/nuclei/*.pt` from the HoVer-Net model, including cached center coordinates, nuclear type and binary labels. This release adds a metadata-only route so the Swin pipeline does not need to run a separate UNI feature encoder solely to create its nucleus cache. It retains the historical coordinate mapping for checkpoint compatibility; see the audit notes for an important geometric limitation. A pre-existing compatible nucleus cache may be placed at `data.source_feature_dir` instead. The `masks` command is optional and exports examples for visual inspection.

### 3. Evaluate and visualize a pretrained classifier

```bash
python -m tbclassifier.main eval-swin --checkpoint weights/best_checkpoint.pth --split test --out runs/eval_test
python -m tbclassifier.main viz-swin --checkpoint weights/best_checkpoint.pth --split test --out runs/viz_test --num-patches 50
```

The evaluator creates four-channel patch caches as needed and computes nucleus classification metrics and region retrieval statistics. The visualizer retains the legacy behavior of showing annotated positive patches. These commands assume a labeled dataset and existing train split for threshold calibration; they are not a turnkey annotation-free clinical inference interface. The pretrained classifier can be loaded without the original Swin-L initialization file, because the full classifier state is loaded strictly. If the checkpoint belongs to a different backbone, update `model.backbone` only after confirming checkpoint metadata.

### 4. Train the Swin-L classifier (optional)

Obtain the original matching Swin-L 22K initialization, configure `model.swin_ckpt`, and use the prepared nucleus cache:

```bash
python -m tbclassifier.main train-swin
python -m tbclassifier.main eval-swin --split val --out runs/eval_val
python -m tbclassifier.main eval-swin --split test --out runs/eval_test
```

Default v21 settings: three epochs, batch size 64, backbone/head learning rates 2e-5/1e-4, hidden size 256, positive weight 10, contrastive temperature 0.1 and contrastive loss weight 0.5. Training saves `runs/checkpoint.pth`, `runs/best_checkpoint.pth`, and `runs/train_log.jsonl`. The historical `accum` config key is not used by this Swin training loop. For limited GPU memory, reduce `train.batch_size`; this changes the contrastive batch composition and may change results.

Earlier frozen-feature commands (`extract`, `extract-swin`, `train`, `eval`, `viz`) are preserved for research reference; the v21 primary route is `prepare-nuclei → train-swin / eval-swin → viz-swin`. These earlier variants and vendored detector training are not end-to-end validated in this release.

## Validation, limitations and reproducibility

```bash
python -m compileall -q tbclassifier mytb hover_net-master
python -m unittest discover -s tests -v
python -m mytb.cli --help
python -m tbclassifier.main --help
```

The release was checked by Python syntax compilation, CLI help execution and synthetic tests for path resolution, grid/label helpers and region metrics. Full GPU training and inference were not executed: clinical inputs and local checkpoint tensors were absent, and the packaging environment did not have the full GPU dependency stack. See [the code audit](docs/CODE_AUDIT.md) for details, including the legacy HoVer-Net coordinate mapping and the exact evaluation changes.

## Acknowledgments and references

This work builds on established public research implementations. Retain upstream copyright notices and comply with their licenses and model-use terms.

- UNI: Chen et al., *Towards a general-purpose foundation model for computational pathology*, Nature Medicine (2024). [Paper](https://doi.org/10.1038/s41591-024-02857-3) · [Code](https://github.com/mahmoodlab/UNI)
- SCAN: Van Gansbeke et al., *SCAN: Learning to Classify Images without Labels*, ECCV (2020). [Code](https://github.com/wvangansbeke/Unsupervised-Classification)
- HoVer-Net: Graham et al., *HoVer-Net: Simultaneous segmentation and classification of nuclei in multi-tissue histology images*, Medical Image Analysis (2019). [Code](https://github.com/vqdang/hover_net)
- Swin Transformer: Liu et al., *Swin Transformer: Hierarchical Vision Transformer using Shifted Windows*, ICCV (2021). [Code](https://github.com/microsoft/Swin-Transformer)
- ITBCC: Lugli et al., *Recommendations for reporting tumor budding in colorectal cancer based on the International Tumor Budding Consensus Conference (ITBCC) 2016*, Modern Pathology (2017). [Paper](https://doi.org/10.1038/modpathol.2017.46)
- DETR and Deformable DETR: [DETR](https://github.com/facebookresearch/detr) · [Deformable DETR](https://github.com/fundamentalvision/Deformable-DETR) (retained exploratory baselines).

## Author and license

**ZENG, Zhenhua — Guangzhou Medical University**

Research code for tumor budding candidate retrieval. The repository owner should choose an explicit license for original project code before public distribution; the Hugging Face model card's MIT label does not automatically license the code or every upstream model. Vendored upstream licenses are retained. Clinical images and annotations may require separate institutional approval and de-identification review before public release.
