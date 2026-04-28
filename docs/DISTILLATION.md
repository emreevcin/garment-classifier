# Knowledge Distillation Pipeline (v1.1.0)

This document covers the v1.1.0 additions to `garment_classifier`:
a MobileNetV3-Small student trained both as a plain baseline and via
knowledge distillation from the v1.0.0 DINO+LoRA classifier. Nothing
in v1.0.0 was modified — every command from the original README still
works exactly as before.

## When to use which model

| Scenario | Recommended model |
|---|---|
| Deployment / latency-sensitive inference | **MobileNetV3-Small (distilled)**: ~10 MB on disk, fast on CPU and mobile, distilled from the high-accuracy DINO teacher. |
| Maximum accuracy on tops/bottoms | **DINO + LoRA (v1.0.0)**: ~7 MB checkpoint *plus* the 1.2 GB DINOv2 backbone in `weights/`. Best raw accuracy; impractical for tight latency or memory budgets. |
| Future / more complex vision tasks (e.g. pose, fine-grained attribute) | **DINO as feature extractor**: keep the v1.0.0 backbone around as a foundation model. See "Future tasks" below. |

The TL;DR: `MobileNetV3-Small` is the production classifier; DINO is
the teacher and the long-term feature backbone for the next research
direction.

## Architecture

```
                ┌───────────────────────────────────────────┐
                │  Shared AutoImageProcessor                │
                │  (resize → center-crop → ImageNet norm)   │
                │  — single source of truth for both        │
                │  teacher and student inputs               │
                └───────────────────┬───────────────────────┘
                                    │ (B, 3, 224, 224)
                  ┌─────────────────┴───────────────────┐
                  ▼                                     ▼
        ┌─────────────────┐                 ┌─────────────────────┐
        │ Teacher (eval,  │                 │ Student (train)     │
        │ no_grad)        │                 │ MobileNetV3-Small   │
        │ DINOv2-large +  │                 │ + Linear(1024, 2)   │
        │ LoRA + head     │                 │                     │
        └────────┬────────┘                 └──────────┬──────────┘
                 │ teacher_logits (B, 2)               │ student_logits (B, 2)
                 │ (detached)                          │
                 └─────────────────┬───────────────────┘
                                   ▼
       L = α · CE(student_logits, labels)
         + (1 − α) · T² · KL(softmax(student/T) ‖ softmax(teacher/T))
```

The teacher is forced into `eval()` mode and `requires_grad_(False)`
in `LightweightTrainer.__init__`, and `teacher_forward()` re-asserts
`teacher.training is False` on every call.

## One-time setup

The `download_assets.py` script now fetches both DINOv2 *and*
MobileNetV3-Small (V1) ImageNet weights:

```bash
python scripts/download_assets.py
```

After this, `weights/` contains:

```
weights/
├── checkpoint.pt                       # v1.0.0 trained DINO+LoRA (if you trained one)
├── dinov2-large/                       # v1.0.0 DINO backbone (~1.2 GB)
└── mobilenet_v3_small/
    └── mobilenet_v3_small.pth          # v1.1.0 MobileNet ImageNet V1 (~10 MB)
```

If you only want to refresh MobileNet without re-downloading DINOv2:

```bash
python scripts/download_assets.py --skip-dinov2
```

## Task 1 — Train the lightweight baseline

Trains MobileNetV3-Small directly on tops/bottoms with no teacher:

```bash
garment-train-lightweight --epochs 5
```

All standard flags are supported (`--batch-size`, `--learning-rate`,
`--num-workers`, `--seed`, `--train-fraction`, ...). Outputs:

* `weights/checkpoint_lightweight.pt`
* `results/metrics_log_lightweight.csv`
* `results/confusion_matrix_lightweight.json`

## Task 3 — Train the distilled student (main task)

Requires a trained DINO checkpoint (v1.0.0):

```bash
# Step 1 (once): train the v1.0.0 teacher.
garment-train --epochs 5

# Step 2: distill into MobileNet.
garment-train-distillation \
    --epochs 5 \
    --teacher-checkpoint weights/checkpoint.pt \
    --temperature 4.0 \
    --alpha 0.5
```

Outputs:

* `weights/checkpoint_distilled.pt`
* `results/metrics_log_distilled.csv`
* `results/confusion_matrix_distilled.json`

Hyperparameter notes:

* `--temperature` (default `4.0`): higher T softens the teacher's
  distribution and exposes more relative-class structure. Hinton's
  canonical default is 4.
* `--alpha` (default `0.5`): weight on the hard-label CE term.
  `1 - alpha` weights the KL term. The `T²` factor in the loss
  preserves gradient magnitude — this is already applied internally.

The teacher is loaded via `GarmentInference`, which inherits the
v1.0.0 triple-anchor label-map validation (`{0: "top", 1: "bottom"}`
must agree across the checkpoint, the package's `LABEL_MAP`, and the
canonical literal). A label-swapped teacher cannot silently corrupt
distillation.

## Task 5 — Compare the three models

After training all three (or any subset of them):

```bash
python scripts/compare_models.py \
    --dino weights/checkpoint.pt \
    --lightweight weights/checkpoint_lightweight.pt \
    --distilled weights/checkpoint_distilled.pt \
    --latency-n 200
```

Writes:

* `results/comparison.json` — flat list of objects, one per model.
* `results/comparison.md` — human-readable Markdown table.

Sample table layout:

| Model | Accuracy | F1 (macro) | F1 top | F1 bottom | Size (MB) | Latency mean (ms) | p50 (ms) | p95 (ms) | N |
|-------|----------|-----------|--------|-----------|-----------|-------------------|----------|----------|---|
| DINO          | 0.9988 | 0.9964 | 0.9993 | 0.9935 | 6.87 | … | … | … | 200 |
| MobileNet     | …      | …      | …      | …      | ~10  | … | … | … | 200 |
| MobileNet+KD  | …      | …      | …      | …      | ~10  | … | … | … | 200 |

Latency is forward-pass-only with explicit accelerator
synchronization on both sides (no I/O, no preprocessing in the timer
window) — comparable across MPS, CUDA, and CPU.

## Inference

Two non-interchangeable inference classes, by design:

```python
# v1.0.0 path: DINO+LoRA checkpoints.
from garment_classifier import GarmentInference
GarmentInference("weights/checkpoint.pt").predict("img.jpg")

# v1.1.0 path: MobileNet student checkpoints (baseline OR distilled).
from garment_classifier import LightweightInference
LightweightInference("weights/checkpoint_distilled.pt").predict("img.jpg")
```

Both return `{"label", "confidence", "latency"}` and both validate
the checkpoint's `label_map` against the canonical anchor at load
time. Cross-loading (e.g. handing a student checkpoint to
`GarmentInference`) is rejected by each class's `REQUIRED_KEYS`
contract.

## Why preprocessing is shared

The single most important invariant of distillation is that the
teacher and student see the *same* tensor. v1.1.0 reuses the DINOv2
`AutoImageProcessor` — the same one v1.0.0 already uses — for both
the student and the teacher in `LightweightTrainer`. The processor
produces 224×224 RGB tensors normalized with the ImageNet mean/std,
which happens to be byte-equivalent to MobileNetV3-Small's
`IMAGENET1K_V1` `transforms()`. So one image processor, one batch
tensor, fed into both networks. No drift possible.

## Future tasks: DINO as a feature extractor

DINO is repositioned in v1.1.0 as a *foundation model*, not the
deployment target. For future tasks (e.g. pose classification, body
landmark estimation, fine-grained attribute prediction) the existing
`GarmentModel` already exposes the full transformer token sequence:

```python
from garment_classifier import GarmentModel

model = GarmentModel()
outputs = model.backbone(pixel_values=pixel_values, return_dict=True)
last_hidden_state = outputs.last_hidden_state    # (B, 1+P, 1024)
cls_features  = last_hidden_state[:, 0]          # global descriptor
patch_tokens  = last_hidden_state[:, 1:]         # spatial features (P patches)
```

A future task only needs to add a different head on top of these
features — the backbone, the LoRA wrapper, and the local-weights
loading contract are all reusable as-is. v1.1.0 deliberately did not
refactor any of that; it simply documents the extension point.

## Disk-space note

A complete v1.1.0 install needs roughly:

* `weights/dinov2-large/` — 1.2 GB (DINO backbone, one-time)
* `weights/mobilenet_v3_small/` — ~10 MB (MobileNet pretrained, one-time)
* `weights/checkpoint.pt` — ~7 MB (v1.0.0 teacher, optional)
* `weights/checkpoint_lightweight.pt` — ~10 MB (baseline, optional)
* `weights/checkpoint_distilled.pt` — ~10 MB (distilled, optional)

Total worst case: ~1.25 GB. The deployment artifact, by contrast,
is just `checkpoint_distilled.pt` (~10 MB) plus the pretrained
MobileNet weights — three orders of magnitude smaller than DINOv2.
