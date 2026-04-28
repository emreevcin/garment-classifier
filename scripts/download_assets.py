"""Download MobileNetV3-Small ImageNet weights for offline inference.

Run once with network access:

    python scripts/download_assets.py

Writes:  weights/mobilenet_v3_small/mobilenet_v3_small.pth

After this, all inference runs fully offline.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Resolve project root regardless of CWD.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = PROJECT_ROOT / "weights" / "mobilenet_v3_small"
WEIGHTS_PATH = WEIGHTS_DIR / "mobilenet_v3_small.pth"


def download_mobilenet_v3_small() -> None:
    if WEIGHTS_PATH.is_file():
        print(f"Already present: {WEIGHTS_PATH}")
        return

    try:
        import torch
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
    except ImportError as exc:
        sys.exit(f"Install torch and torchvision first: {exc}")

    print("Downloading MobileNetV3-Small IMAGENET1K_V1 weights …")
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), WEIGHTS_PATH)
    size_mb = WEIGHTS_PATH.stat().st_size / 1_048_576
    print(f"Saved {size_mb:.1f} MB → {WEIGHTS_PATH}")


if __name__ == "__main__":
    download_mobilenet_v3_small()
