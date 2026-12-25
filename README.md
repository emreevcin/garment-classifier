# garment-classifier

**Do you need a 1.2 GB Vision Transformer in production to classify isolated garment crops, or can a 9.8 MB CNN match it?**

`garment_classifier` is an offline-first PyTorch library for binary garment classification (`top` vs. `bottom`). It fine-tunes `facebook/dinov2-large` (`ViT-L/14`) with LoRA adapters, implements Hinton knowledge distillation (`CE + T²·KL`) into `MobileNetV3-Small`, and benchmarks accuracy against disk footprint and device-synchronized forward-pass latency.

Because `MobileNetV3-Small` retained **99.75%** validation accuracy (within **0.11 pp** of `DINOv2-large`) while running **14× faster** on a **120× smaller backbone**, this repository ships both the full research/distillation suite on `main` and a zero-`transformers` production inference package on [`release/production-mobilenet`](https://github.com/emreevcin/garment-classifier/tree/release/production-mobilenet) ([Release `v1.2.0`](https://github.com/emreevcin/garment-classifier/releases/tag/v1.2.0)).

## Benchmark summary

| Model | Branch / Release | Val Accuracy | Macro F1 | Backbone Size | Checkpoint | Runtime Dependencies |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| DINOv2-large + LoRA (refined merge) | `main` ([`v1.0.0`](https://github.com/emreevcin/garment-classifier/releases/tag/v1.0.0)) | **99.88%** | **99.64%** | 1.2 GB | 6.6 MB | `torch`, `transformers`, `peft` |
| DINOv2-large + LoRA (base split) | `main` (`v1.1.0`) | 99.86% | 99.59% | 1.2 GB | 6.6 MB | `torch`, `transformers`, `peft` |
| MobileNetV3-Small (production) | [`release/production-mobilenet`](https://github.com/emreevcin/garment-classifier/tree/release/production-mobilenet) ([`v1.2.0`](https://github.com/emreevcin/garment-classifier/releases/tag/v1.2.0)) | **99.75%** | — | **9.8 MB** *(120× smaller)* | **5.9 MB** | `torch`, `torchvision`, `numpy`, `Pillow` |

*Refined teacher validation metrics on the merged Fashion Product Images + VITON-HD split (`--max-top-bottom-ratio 7.0`): `top` F1 = **99.93%**, `bottom` F1 = **99.35%**. Single-image forward-pass latency is **14× faster** on `MobileNetV3-Small` than on `DINOv2-large + LoRA`.*

---

## Repository tracks

| Track | Branch | Purpose |
| --- | --- | --- |
| **Research & Distillation (`v1.1.0`)** | `main` | Offline `DINOv2-large` LoRA fine-tuning, balanced multi-dataset merging, `MobileNetV3-Small` student baseline & Hinton KD (`CE + T²·KL`), latency/footprint comparison harness, and 69-test suite. See [docs/DISTILLATION.md](docs/DISTILLATION.md). |
| **Production Inference (`v1.2.0`)** | [`release/production-mobilenet`](https://github.com/emreevcin/garment-classifier/tree/release/production-mobilenet) | Stripped inference-only package (`torch`, `torchvision`, `numpy`, `Pillow` only—no `transformers`, `peft`, or training modules). Accepts in-memory `PIL.Image` or `(H, W, 3)` `uint8` `NumPy` arrays. |

---

## Quickstart

### Option A — Lightweight production inference (`v1.2.0`, 15.7 MB total weights)

```bash
git clone -b release/production-mobilenet https://github.com/emreevcin/garment-classifier.git
cd garment-classifier
python -m venv .venv && source .venv/bin/activate
pip install -e .

mkdir -p weights/mobilenet_v3_small
gh release download v1.2.0 -R emreevcin/garment-classifier --pattern checkpoint_lightweight.pt --dir weights/
gh release download v1.2.0 -R emreevcin/garment-classifier --pattern mobilenet_v3_small.pth --dir weights/mobilenet_v3_small/
```

```python
from PIL import Image
from garment_classifier import LightweightInference

infer = LightweightInference("weights/checkpoint_lightweight.pt")
print(infer.predict(Image.open("shirt.jpg")))
# {"label": "top", "confidence": 0.9999}
```

### Option B — DINOv2 + LoRA training, distillation & comparison (`main`)

```bash
git clone https://github.com/emreevcin/garment-classifier.git
cd garment-classifier
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# One-time weight download (the only script that touches the network)
python scripts/download_assets.py
```

To run offline inference directly with the released `DINOv2-large + LoRA` checkpoint:

```bash
gh release download v1.0.0 -R emreevcin/garment-classifier --pattern checkpoint_refined.pt --dir weights/
```

```python
from garment_classifier import GarmentInference

infer = GarmentInference("weights/checkpoint_refined.pt")
print(infer.predict("shirt.jpg"))
# {"label": "top", "confidence": 0.999, "latency": 0.041}
```

To train the teacher, distill into `MobileNetV3-Small`, and benchmark all three checkpoints (`N=200` synchronized forward passes):

```bash
# 1. Place Kaggle Fashion Product Images (Small) under ./data/{styles.csv,images/}
# 2. Train DINOv2-large + LoRA teacher
garment-train --epochs 5 --batch-size 32

# 3. Train MobileNetV3-Small baseline and distilled student (T=4.0, alpha=0.5)
garment-train-lightweight --epochs 5
garment-train-distillation --epochs 5 --teacher-checkpoint weights/checkpoint.pt --temperature 4.0 --alpha 0.5

# 4. Generate accuracy, F1, checkpoint-size, and p50/p95 latency report
python scripts/compare_models.py \
  --dino weights/checkpoint.pt \
  --lightweight weights/checkpoint_lightweight.pt \
  --distilled weights/checkpoint_distilled.pt \
  --latency-n 200
```

Optional multi-dataset refinement with VITON-HD cloth crops:

```bash
garment-train \
  --epochs 3 --batch-size 4 \
  --cloth-json data/vitonhd_train_tagged.json \
  --resume-from weights/checkpoint.pt \
  --checkpoint-path weights/checkpoint_refined.pt \
  --max-top-bottom-ratio 7.0
```

---

## Engineering invariants

- **Strict offline runtime:** After `scripts/download_assets.py` populates `./weights/`, neither training nor inference performs network calls (`local_files_only=True`).
- **Verified LoRA & label-map contracts:** `GarmentModel` verifies at construction time that all 72 `query`/`key`/`value` projections on `DINOv2-large` were wrapped and remain trainable (`rank=8`, `alpha=16`, `dropout=0.05`). Both `GarmentInference` and `LightweightInference` assert `{0: "top", 1: "bottom"}` across the checkpoint metadata, `LABEL_MAP`, and an explicit API literal so mislabeled checkpoints fail immediately.
- **Zero teacher-student preprocessing drift:** Teacher and student share identical `224×224` RGB ImageNet normalization in `LightweightTrainer`, feeding the exact same batch tensor into the frozen `eval()`-locked teacher and student.
- **Balanced dataset merge & collapse guard:** `MergedDataset` preserves all base training examples, caps the `top:bottom` class ratio (`--max-top-bottom-ratio`), and aborts a run if per-class validation F1 falls below `--min-per-class-f1` (default `0.30`).
- **Synchronized latency measurement:** Inference performs an automatic warm-up forward pass at initialization and synchronizes CUDA/MPS streams on both sides of the timer so reported latency measures compute rather than kernel queuing.

---

## Project layout

```text
.
├── garment_classifier/
│   ├── api.py                  # GarmentInference (DINOv2 + LoRA)
│   ├── lightweight_api.py      # LightweightInference (MobileNetV3-Small)
│   ├── model.py                # DINOv2-large + verified LoRA wrapper + MLP head
│   ├── lightweight_model.py    # MobileNetV3-Small student architecture
│   ├── distillation.py         # Pure Hinton CE + T^2 * KL loss & frozen-teacher forward
│   ├── trainer.py              # Teacher training loop, safety checks, metrics logging
│   ├── lightweight_trainer.py  # Baseline & distilled student training loop
│   ├── compare.py              # Accuracy, F1, size, and p50/p95 latency benchmark
│   ├── dataset.py              # FashionDataset with hashed image-validation cache
│   ├── cloth_dataset.py        # VITON-HD clean-garment dataset loader
│   ├── merged_dataset.py       # Ratio-bounded multi-source dataset merge
│   ├── cli.py                  # `garment-train` entry point
│   ├── lightweight_cli.py      # `garment-train-lightweight` & `garment-train-distillation`
│   └── config.py               # Central paths, hyperparameters, deterministic seeding
├── docs/DISTILLATION.md        # Detailed distillation architecture & CLI reference
├── scripts/                    # Asset downloader & model comparison CLI
└── tests/                      # 69-test pytest suite (58 run on CPU with zero weights/data)
```

---

## Testing

```bash
pytest tests/ -q
```

The default test suite is deterministic and runs on CPU without `DINOv2` weights, `MobileNet` weights, or external datasets (`58 passed`, with `11` local-weight integration tests automatically skipped when `./weights/` is absent). It verifies label-map contracts, stratified split determinism, ratio-bounded dataset merging, hand-computed Hinton KL+CE reference values, gradient isolation from the frozen teacher, and inference output schemas.

## Scope and limitations

- **Isolated single-garment crops only:** Trained on product/catalog garment images (`Topwear`/`Outwear` vs. `Bottomwear`/`Skirts`/`Pants`). Multi-person scenes, full-body outfits showing both top and bottom simultaneously, and one-piece categories (dresses, accessories) are out of scope.
- **Uncalibrated softmax scores:** `confidence` reports raw max-softmax probability; apply post-hoc temperature scaling on a held-out calibration split if calibrated probabilities are required.

## License

MIT — see [LICENSE](LICENSE).
