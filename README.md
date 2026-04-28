# garment_classifier

> Offline-first binary garment classifier (Topwear vs. Bottomwear) built on
> `facebook/dinov2-large` with LoRA adapters. Fully local execution after
> a one-time weight download.

| Metric (val) | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---:|---:|---:|
| Accuracy | 0.9983 | 0.9986 | **0.9988** |
| F1 (macro) | 0.9949 | 0.9959 | **0.9964** |
| F1 (top) | 0.9990 | 0.9992 | **0.9993** |
| F1 (bottom) | 0.9908 | 0.9926 | **0.9935** |

Values copied verbatim from `results/metrics_log_refined.csv` (refinement
run, fashion + cloth merged dataset, no-worsen-ratio cap = 7.0).

---

## What it does

A single Python library and CLI that:

* Loads `facebook/dinov2-large` strictly from local weights — **no network
  access at training or inference time** after the one-time asset download.
* Adapts the backbone with LoRA on the `query`, `key`, and `value`
  attention projections (72 injection sites on DINOv2-large).
* Trains a small `Linear → GELU → Dropout → Linear` head on the CLS token.
* Classifies isolated garment images as **`top`** or **`bottom`** through a
  stable `predict()` API:

```python
from garment_classifier import GarmentInference

infer = GarmentInference("weights/checkpoint.pt")
result = infer.predict("path/to/image.jpg")
# {"label": "top", "confidence": 0.999, "latency": 0.07}
```

## Architecture

```
input image (any size)
        │
        ▼
AutoImageProcessor  ─── shared by training & inference
        │   (resize → center-crop → normalize → 224×224 RGB)
        ▼
DINOv2-large backbone (frozen)
        │   query/key/value linears wrapped with LoRA
        │   (rank 8, alpha 16, dropout 0.05)
        ▼
last_hidden_state[:, 0]  (CLS token, dim=1024)
        │
        ▼
Linear(1024 → 512) → GELU → Dropout(0.1) → Linear(512 → 2)
        │
        ▼
logits  →  softmax  →  argmax  →  {0: "top", 1: "bottom"}
```

The LoRA injection is verified at construction time:

* Pre-wrap: target module names (`query`, `key`, `value`) must exist on
  the loaded backbone, otherwise `RuntimeError`.
* Post-wrap: the actual number of LoRA injection sites must equal the
  count from the pre-wrap walk (catches partial injection).
* Post-freeze: at least one `lora_*` parameter must remain trainable.

## Quickstart

### 1. Install

```bash
git clone <your-repo-url> garment_classifier
cd garment_classifier
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

For the test suite: `pip install -e ".[dev]"`.

### 2. Download DINOv2 weights (one-time, online)

```bash
python scripts/download_assets.py
```

This populates `./weights/dinov2-large/` with real files (not symlinks
into the Hugging Face cache). After this step the entire pipeline runs
fully offline.

### 3. Place the dataset (manual, license-restricted)

The Fashion Product Images (Small) dataset is hosted on Kaggle and
requires authenticated access. Download it manually and place under
`./data/`:

```
data/
  styles.csv
  images/
    1163.jpg
    1164.jpg
    ...
```

Optionally, for the cloth refinement integration, also provide:

```
data/
  vitonhd_train_tagged.json   # VITON-HD-style category-tagged JSON
  cloth/
    00000_00.jpg
    ...
```

### 4. Train

```bash
garment-train --epochs 5 --batch-size 32
```

A short smoke run for sanity:

```bash
garment-train --epochs 1 --batch-size 8 --num-workers 0
```

Training writes:

* `weights/checkpoint.pt` — the trained model artifacts.
* `results/metrics_log.csv` — per-epoch scalar metrics.
* `results/confusion_matrix_final.json` — final-epoch confusion matrix.

### 5. Refinement training (optional)

To incorporate the cloth dataset on top of an existing checkpoint:

```bash
garment-train \
  --epochs 3 \
  --batch-size 4 \
  --cloth-json data/vitonhd_train_tagged.json \
  --resume-from weights/checkpoint.pt \
  --checkpoint-path weights/checkpoint_refined.pt \
  --max-top-bottom-ratio 7.0
```

The merge logic preserves every original training sample, adds all
cloth bottoms, and adds cloth tops up to whatever budget keeps the
merged top:bottom ratio at or below `--max-top-bottom-ratio`. A
minority-class collapse detector fails the run at end-of-training if
either class's val F1 falls below `--min-per-class-f1` (default 0.30)
or if the model never predicts both classes.

### 6. Inference

```python
from garment_classifier import GarmentInference

infer = GarmentInference("weights/checkpoint.pt")
print(infer.predict("path/to/garment.jpg"))
# {"label": "bottom", "confidence": 0.987, "latency": 0.041}
```

## Inference API

`GarmentInference.predict(image_path)` returns **exactly**:

```python
{"label": str, "confidence": float, "latency": float}
```

* **`label`** — one of `"top"` or `"bottom"`. There are no other label
  values; the canonical mapping `{0: "top", 1: "bottom"}` is asserted at
  load time against three independent sources (the checkpoint's saved
  map, the package's `LABEL_MAP`, and a literal anchor in `api.py`).
* **`confidence`** — the raw max-softmax probability of the predicted
  class. **It is not a calibrated probability.** Modern neural networks
  trained with cross-entropy (especially class-weighted) are well known
  to be overconfident; a reported 0.95 should not be interpreted as
  "95% chance of being correct" in evaluation contexts. For thesis-grade
  uncertainty quantification, apply temperature scaling on a held-out
  calibration set post-hoc; this method intentionally does not.
* **`latency`** — model forward-pass time in seconds. Disk I/O,
  preprocessing, and softmax are excluded. Accelerator synchronization
  (CUDA `synchronize()` / MPS `synchronize()`) is performed on both
  sides of the timer so wall-clock time reflects compute, not kernel
  queuing.

The library performs a single warm-up forward pass at `GarmentInference`
construction so the *first* `predict()` call's latency is representative
of subsequent calls.

## Training CLI

| Flag | Default | Notes |
|---|---|---|
| `--epochs` | `5` | Number of training epochs. |
| `--batch-size` | `32` | Per-step batch size. |
| `--learning-rate` | `1e-4` | AdamW learning rate. |
| `--weight-decay` | `1e-2` | AdamW weight decay. |
| `--lora-rank` | `8` | LoRA rank `r`. |
| `--lora-alpha` | `16` | LoRA scaling factor. |
| `--lora-dropout` | `0.05` | Dropout inside LoRA layers. |
| `--num-workers` | `4` | DataLoader worker processes. |
| `--seed` | `42` | RNG seed (Python, NumPy, torch, cuDNN deterministic). |
| `--train-fraction` | `0.8` | Fraction of samples in the training split. |
| `--styles-csv` | `./data/styles.csv` | Path to the Fashion CSV. |
| `--images-dir` | `./data/images` | Path to the Fashion images. |
| `--cloth-json` | (none) | Optional VITON-HD-style JSON to merge in. |
| `--cloth-images-dir` | `./data/cloth` | Path to cloth images. |
| `--max-new-data-fraction` | `0.6` | Cap on cloth share of merged train. |
| `--max-top-bottom-ratio` | (auto) | Cap on merged top:bottom ratio; default = the existing fashion train ratio. |
| `--resume-from` | (none) | Existing checkpoint to load before training. |
| `--min-per-class-f1` | `0.3` | End-of-training F1 floor; below it the run fails. |
| `--checkpoint-path` | `./weights/checkpoint.pt` | Output checkpoint path. |
| `--metrics-log` | `./results/metrics_log.csv` | Output metrics CSV. |
| `--confusion-matrix-path` | `./results/confusion_matrix_final.json` | Output confusion-matrix JSON. |

## Project layout

```
.
├── garment_classifier/
│   ├── __init__.py        # Public re-exports
│   ├── api.py             # GarmentInference
│   ├── cli.py             # Training entry point (the only one)
│   ├── cloth_dataset.py   # ClothDataset (VITON-HD-style)
│   ├── config.py          # Paths, hyperparameters, get_device, set_seed
│   ├── dataset.py         # FashionDataset (Topwear/Bottomwear)
│   ├── merged_dataset.py  # MergedDataset + balanced merge helper
│   ├── model.py           # GarmentModel (DINOv2 + LoRA + head)
│   └── trainer.py         # Trainer (loop, metrics, checkpoint, safety checks)
├── scripts/
│   ├── download_assets.py # The only script that touches the network
│   └── run_training.py    # Thin convenience wrapper for `garment-train`
├── tests/                 # CPU-only, deterministic test suite
├── setup.py
├── requirements.txt       # Frozen runtime versions for reproducibility
└── README.md              # This file
```

## Reproducibility

* `--seed` (default `42`) seeds Python `random`, NumPy, PyTorch (CPU and
  active accelerator), and pins `PYTHONHASHSEED` for fork-safe DataLoader
  workers. On CUDA, also enables `cudnn.deterministic=True` and disables
  `cudnn.benchmark`.
* The training DataLoader gets a per-worker `_seed_worker` hook plus a
  seeded `torch.Generator` so shuffle order is byte-identical across
  runs with the same seed.
* The dataset's stratified train/val split is deterministic.
* The validated-image index is cached to a JSON file alongside
  `styles.csv`, keyed by file mtime AND a content-hash of `(filename,
  size)` tuples, so any add/remove/resize invalidates the cache.

## Checkpoint format

The trained checkpoint at `./weights/checkpoint.pt` is a single
`torch.save`-serialized dict with the following schema (this is the
**v1.0.0 contract** — future versions must keep these keys loadable):

```python
{
    "lora_state_dict": dict[str, Tensor],   # LoRA adapter weights
    "head_state_dict": dict[str, Tensor],   # Classification head weights
    "label_map": {0: "top", 1: "bottom"},   # The canonical anchor
    "config_snapshot": {                    # Training hyperparameters
        "num_epochs": int, "batch_size": int, "learning_rate": float,
        "weight_decay": float, "train_class_counts": dict,
        "val_class_counts": dict, "planned_train_steps": int,
        "actual_train_steps": int,
    },
    "model_config": {                       # Model-shaping hyperparameters
        "lora_rank": int, "lora_alpha": int, "lora_dropout": float,
        "target_modules": list[str], "num_classes": int,
        "head_hidden_dim": int, "head_dropout": float,
        "backbone_hidden_size": int,
    },
    "optimizer_state_dict": dict,           # Optional (resume support)
}
```

`GarmentInference` rebuilds the model from `model_config` exactly, then
loads the LoRA + head state. A label-map mismatch (checkpoint vs.
package vs. canonical literal) is a hard error — silently mislabeled
predictions are impossible.

## Scope and limitations

* **Single-garment classification** only. The model is trained on
  cleanly-isolated apparel images. It is **not designed** for:
  * Multi-object scenes (bag of clothes on a table).
  * Full outfits where multiple garments are visible (a person wearing a
    shirt and pants — the model will pick whichever signal dominates).
  * Street / lifestyle photography where context dominates the garment.
* **Single-image inference only.** `predict()` accepts one image path
  per call. There is **no batch inference API** in v1.0.0; for higher
  throughput, wrap calls in a loop on the caller side.
* **Two classes only**: `top` (Topwear, Outwear) and `bottom`
  (Bottomwear, Skirts, Pants). Dresses, swimsuits, and accessories are
  out of scope and are filtered out of training data.
* **Uncalibrated `confidence`** — see the API section above.
* **No on-the-fly augmentation** — preprocessing is what the
  `AutoImageProcessor` does and nothing more, so train/inference parity
  is exact.

## Testing

```bash
pytest tests/ -q
```

The default suite is **CPU-only**, **deterministic**, and **does not
require DINOv2 weights or any real dataset**. It exercises:

* `LABEL_MAP` and seeding invariants.
* `FashionDataset` and `ClothDataset` parsing, label mapping, and
  validation against synthesized tiny fixtures.
* `MergedDataset` balanced-merge math (ratio cap, no fashion data lost,
  both classes present, deterministic across runs).
* `GarmentInference` checkpoint validation, output schema, label
  values, and CPU-path correctness.

Tests in `tests/test_model.py` are auto-skipped when DINOv2 weights are
absent; on a developer machine with weights downloaded, they verify
LoRA injection and range validation.

## v1.1.0 — Lightweight student + knowledge distillation

v1.1.0 adds a small, fast deployment classifier alongside the v1.0.0
DINO+LoRA pipeline. Nothing in v1.0.0 was modified.

* **MobileNetV3-Small baseline.** ~10 MB on disk, trained directly on
  tops/bottoms via `garment-train-lightweight`.
* **Knowledge-distilled student.** Same MobileNet architecture, but
  trained against a frozen DINO teacher with the standard Hinton
  CE+KL loss (`α·CE + (1-α)·T²·KL`). Run via
  `garment-train-distillation --teacher-checkpoint weights/checkpoint.pt`.
* **Side-by-side comparison.** `python scripts/compare_models.py`
  produces accuracy / F1 / model-size / latency numbers for all three
  models.

See [docs/DISTILLATION.md](docs/DISTILLATION.md) for the full guide
(when to use which model, training commands, comparison-table layout,
and notes on reusing DINO as a feature extractor for future tasks
such as pose).

## License

MIT — see [LICENSE](LICENSE).
