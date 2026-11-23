<div align="center">

# Faster R-CNN Deep Object Detection — ResNet-50 FPN, Chunked Browser Runtime & FastAPI

**Two-Stage Object Detection Achieving `81.75%` Test mAP@0.50 on PASCAL VOC 2007 (`4,952` Test Images), Delivered via SHA-256 Chunked ONNX (`158.39 MiB`) and Hardened FastAPI Serving**

[![Live Studio](https://img.shields.io/badge/LIVE_STUDIO-abdulqader--alshihabi.github.io/Faster--RCNN-6366F1?style=for-the-badge&logo=googlechrome&logoColor=white)](https://abdulqader-alshihabi.github.io/Faster-RCNN-Object-Detection/)
[![Colab Notebook](https://img.shields.io/badge/COLAB-FasterRCNN_VOC2007_Portfolio.ipynb-F59E0B?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/Abdulqader-Alshihabi/Faster-RCNN-Object-Detection/blob/main/notebooks/FasterRCNN_VOC2007_Portfolio.ipynb)
[![Test mAP](https://img.shields.io/badge/PASCAL_VOC_2007-81.75%25_Test_mAP%400.50-10B981?style=for-the-badge)](#pascal-voc-2007-quantitative-benchmarks)
[![Architecture](https://img.shields.io/badge/ResNet--50_FPN-41.40M_Params-3B82F6?style=for-the-badge&logo=pytorch&logoColor=white)](#two-stage-detector-architecture--parameter-profile)

[Live Studio](https://abdulqader-alshihabi.github.io/Faster-RCNN-Object-Detection/) &nbsp;|&nbsp; [Engineering Fixes](#four-hard-engineering-problems-solved) &nbsp;|&nbsp; [Model Anatomy](#two-stage-detector-architecture--parameter-profile) &nbsp;|&nbsp; [VOC Benchmarks](#pascal-voc-2007-quantitative-benchmarks) &nbsp;|&nbsp; [Runtime & Extensibility](#hybrid-runtime--extensibility)

---

| System Dimension | Verified Specification | Engineering Highlight |
| :--- | :--- | :--- |
| **Backbone & Head** | `fasterrcnn_resnet50_fpn` (`COCO_V1`) | **`41,396,536`** total params (`107,625` trainable predictor params) |
| **Dataset Evaluation** | PASCAL VOC 2007 (`21` label indices) | `2,501` train / `2,510` val / **`4,952` held-out test images** |
| **Detection Accuracy** | **`81.65%` Val** · **`81.75%` Test mAP@0.50** | Evaluated with official `VOC2007Metric` (`11-point AP, IoU > 0.5`) |
| **GPU Inference Speed** | **`24.45 ms` Median** · `36.18 ms` P95 | Measured across `20` test images on `NVIDIA A100-SXM4-40GB` |
| **Static Delivery Format** | `166,079,656 B` (`158.39 MiB`) ONNX | Split into three `60 MiB` SHA-256 verified parts (`part-0..2.bin`) |
| **Backend API (`FastAPI`)** | `backend/app.py` (`POST /predict`) | EXIF-safe Pillow normalization, `10 MB` guard, `FrozenBatchNorm2d` restore |

</div>

---

## Engineering Context: Why Two-Stage Detectors Are Hard to Ship

Unlike lightweight single-shot Nano models, two-stage detectors such as **Faster R-CNN ResNet-50 FPN** deliver high multi-scale recall at the cost of heavy tensor graphs (`~158 MiB` ONNX), strict batch-norm calibration (`FrozenBatchNorm2d.eps`), and complex Region Proposal pipelines. This repository bridges full A100 PyTorch training, deterministic FastAPI backend serving, and chunked static delivery for static hosts like GitHub Pages.

<div align="center">
  <img src="assets/diagrams/diagram-1-problems-solved.png" alt="Four Two-Stage Object Detection Engineering Challenges Solved" width="100%" />
</div>

---

## Four Hard Engineering Problems Solved

1. **Beating GitHub's `100 MB` File Limit (`scripts/export_browser.py` + `docs/inference-worker.js`):** Exporting ResNet-50 FPN at `opset_version=17` produces a `166,079,656`-byte binary (`part-0.bin`: `62.91 MB`, `part-1.bin`: `62.91 MB`, `part-2.bin`: `40.25 MB`). `export_browser.py` shards the ONNX file into `60 MiB` chunks with SHA-256 checksums recorded in `docs/model/export.json`; `docs/inference-worker.js` fetches, concatenates into a `Uint8Array`, and boots `onnxruntime-web@1.23.2` inside a dedicated Web Worker (`numThreads = 1`).
2. **Preventing Silent `FrozenBatchNorm2d` Epsilon Drift (`backend/voc_detector.py`):** Initializing `fasterrcnn_resnet50_fpn` naively downloads upstream weights or resets `FrozenBatchNorm2d.eps`. `restore_detector()` constructs `resnet_fpn_backbone("resnet50", weights=None, norm_layer=FrozenBatchNorm2d)` offline, replays exact saved `layer.eps = saved["frozen_bn_eps"]` values, and validates `load_state_dict(..., strict=True)` under `weights_only=True`.
3. **1-Based VOC XML Edge Alignment (`notebooks/FasterRCNN_VOC2007_Portfolio.ipynb`):** `read_target()` corrects PASCAL VOC's 1-indexed `xmin`/`ymin` tags into zero-based box edges before training (`2,501` train / `2,510` val / `4,952` test).
4. **Atomic Crash Recovery:** Every epoch flushes `last.pt` (`optimizer`, `history`, `best_head`) via `.tmp` atomic swaps so preemptible GPU sessions never corrupt checkpoints.

---

## Two-Stage Detector Architecture & Parameter Profile

By freezing pretrained `COCO_V1` representations and fine-tuning strictly the 21-class `FastRCNNPredictor` (`107,625` params = `0.26%` of total weights), the detector converges smoothly in just `10` epochs (`SGD lr=0.005`, `momentum=0.9`, `weight_decay=0.0005`, `batch_size=2`):

<div align="center">
  <img src="assets/diagrams/diagram-2-architecture.png" alt="Faster R-CNN ResNet-50 FPN Layer Budget and Parameter Breakdown" width="100%" />
</div>

| Architectural Stage | Parameter Count | Status During Fine-Tuning |
| :--- | :--- | :--- |
| `backbone` (ResNet-50) | `23,454,912` | Frozen (`FrozenBatchNorm2d` eps preserved) |
| `feature_pyramid` (FPN) | `3,344,384` | Frozen multi-scale lateral feature extractor |
| `region_proposals` (RPN) | `593,935` | Frozen proposal generator (`box_score_thresh=0.01`, max `100` dets) |
| `roi_pool` (Multi-Scale RoIAlign) | `0` | Deterministic `7x7` crop alignment |
| `box_head` (2-Layer MLP) | `13,895,680` | Frozen RoI semantic feature projector |
| `predictor` (`FastRCNNPredictor`) | **`107,625`** | **Trainable 21-class (`__background__` + 20 VOC) classifier & box regressor** |
| **Total Model Budget** | **`41,396,536`** | **Total Epoch-10 Mean Loss: `0.29091`** |

---

## PASCAL VOC 2007 Quantitative Benchmarks

Measured directly from `results/manifest.json`, `results/test_metrics.json`, `results/per_class_ap.csv`, and `results/latency.json` using official **`VOC2007Metric` (`11-point AP @ IoU > 0.50`, excluding `difficult` boxes)**:

<div align="center">
  <img src="assets/diagrams/diagram-3-voc-benchmarks.png" alt="PASCAL VOC 2007 Test mAP@0.50 and Per-Class Average Precision" width="100%" />
</div>

### Representative Test Set Per-Class AP (`4,952` Test Images · Overall Test mAP = `81.75%`)

- **Top Performing Categories:** `aeroplane` (`89.27%`), `bus` (`88.65%`), `car` (`88.36%`), `cow` (`87.81%`), `horse` (`87.72%`), `person` (`87.62%`).
- **Cluttered / Small-Scale Categories:** `pottedplant` (`60.80%`), `chair` (`65.74%`), `boat` (`72.21%`).
- **Epoch-10 Training Loss Breakdown:** `loss_classifier = 0.09615`, `loss_box_reg = 0.16238`, `loss_objectness = 0.01552`, `loss_rpn_box_reg = 0.01686`.

### Bundled Benchmark Validation Scenes (`docs/examples/`)

<div align="center">
  <img src="docs/examples/000001.png" alt="PASCAL VOC 2007 Benchmark Scene 000001 — Person and Companion Dog" width="46%" />
  &nbsp;&nbsp;
  <img src="docs/examples/000003.png" alt="PASCAL VOC 2007 Benchmark Scene 000003 — Architecture and Multi-Scale Furniture" width="46%" />
  <p><em>Paired VOC benchmark scenes (`000001.png` & `000003.png` with precomputed RoI inspector proposals in `docs/examples/*.json`).</em></p>
</div>

---

## Hybrid Runtime & Extensibility

<div align="center">
  <img src="assets/diagrams/diagram-4-dual-runtime-extensibility.png" alt="Dual Runtime Architecture: Chunked Web Worker paired with Hardened FastAPI Serving" width="100%" />
</div>

- **FastAPI Serving (`backend/app.py`):** Expose live PyTorch GPU/CPU inference via `uvicorn backend.app:app`, enforcing JPG/PNG/WebP MIME validation, `10 MB` payload cap, `ImageOps.exif_transpose()` orientation normalization, and `SITE_ORIGINS` CORS filtering.
- **Static Browser Demo Mode Notice:** Both the FastAPI backend (`backend/app.py`) and SHA-256 chunked Web Worker (`docs/inference-worker.js`) are fully implemented in-repo, while the GitHub Pages frontend (`docs/app.js`) defaults to precomputed VOC examples with live confidence threshold filtering (`0.10–0.95`) and uses placeholder proposals on custom file drops unless configured with `window.DETECTOR_API_URL` or worker bindings.
- **Extensibility Seams:** Swap `CLASSES` in `voc_detector.py` (keeping `"__background__"` at index `0`), unfreeze backbone layers for new domains, align `scripts/export_browser.py` output path to `docs/model`, and bind `docs/config.js` to any deployed FastAPI instance.

<div align="center">

[Launch Live Detection Studio](https://abdulqader-alshihabi.github.io/Faster-RCNN-Object-Detection/) &nbsp;|&nbsp; [Portfolio](https://abdulqader-alshihabi.github.io/) &nbsp;|&nbsp; [LinkedIn](https://www.linkedin.com/in/abdulqader-alshihabi-859b19260/) &nbsp;|&nbsp; Built by **Abdulqader Alshihabi**

</div>
