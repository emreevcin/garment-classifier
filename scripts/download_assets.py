"""Download DINOv2 weights into the local ``./weights/`` directory.

This is the **only** script in the project that performs network I/O.
Run it once, with internet access, before any training or inference:

::

    python scripts/download_assets.py

It fetches ``facebook/dinov2-large`` from Hugging Face and persists
both the model and its image processor as **real files** (not
~/.cache/huggingface symlinks) inside
``./weights/dinov2-large/``. After this completes successfully, the
entire pipeline -- training, validation, inference -- can run in a
fully air-gapped environment without re-touching the network.

Dataset acquisition is intentionally NOT automated by this script.
The Fashion Product Images (Small) dataset is hosted on Kaggle and
requires authenticated access; it must be downloaded manually and
placed under ``./data/`` with the following structure:

::

    ./data/
        styles.csv
        images/
            <id>.jpg
            ...

See the dataset's Kaggle page for download instructions.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import torch
from transformers import AutoImageProcessor, AutoModel
from torchvision.models import (
    MobileNet_V3_Small_Weights,
    mobilenet_v3_small,
)

from garment_classifier.config import (
    DINOV2_DIR,
    DINOV2_MODEL_ID,
    MOBILENET_WEIGHTS_DIR,
    MOBILENET_WEIGHTS_PATH,
    WEIGHTS_DIR,
)


logger = logging.getLogger("download_assets")


def download_dinov2(target_dir: Path = DINOV2_DIR) -> None:
    """Fetch DINOv2 model + processor and write them under ``target_dir``.

    Both artifacts are saved via ``save_pretrained``, which writes
    real files (config.json, model.safetensors, preprocessor_config.json,
    ...) -- no symlinks into the Hugging Face cache. This is what
    makes subsequent runs offline-safe.

    Args:
        target_dir: Destination directory. Defaults to
            :data:`~garment_classifier.config.DINOV2_DIR`.

    Raises:
        OSError: If the destination cannot be created or written to.
    """
    target_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Downloading DINOv2 model %s ...", DINOV2_MODEL_ID)
    model = AutoModel.from_pretrained(DINOV2_MODEL_ID)
    model.save_pretrained(str(target_dir))
    logger.info("Saved model weights to %s", target_dir)

    logger.info("Downloading DINOv2 image processor %s ...", DINOV2_MODEL_ID)
    processor = AutoImageProcessor.from_pretrained(DINOV2_MODEL_ID)
    processor.save_pretrained(str(target_dir))
    logger.info("Saved image processor to %s", target_dir)

    # Verify that all files we depend on at runtime are present and
    # are real files (not symlinks pointing at the HF cache, which
    # would break in air-gapped contexts).
    _verify_offline_completeness(target_dir)
    logger.info(
        "DINOv2 assets are present at %s and ready for offline use.",
        target_dir,
    )


def _verify_offline_completeness(target_dir: Path) -> None:
    """Assert the saved directory is genuinely self-contained AND usable.

    Performs two layers of checks:

    1. **File-presence**: required files exist and are real files
       (not symlinks into ``~/.cache/huggingface``, which would
       silently break in air-gapped environments).
    2. **Reconstruction**: re-load both the model and the image
       processor from ``target_dir`` with ``local_files_only=True``.
       File presence alone is insufficient -- a partially valid
       folder could load configs but produce silently wrong
       preprocessing if e.g. ``preprocessor_config.json`` is
       missing fields. Calling ``from_pretrained`` is the only way
       to prove the saved artifacts will actually work at runtime.

    Raises:
        RuntimeError: If any file-presence check fails, or if either
            ``from_pretrained`` round-trip fails.
    """
    required = ["config.json", "preprocessor_config.json"]
    weights_options = ["model.safetensors", "pytorch_model.bin"]

    for name in required:
        path = target_dir / name
        if not path.is_file():
            raise RuntimeError(
                f"Expected file {path} was not created by "
                "save_pretrained. The download appears incomplete."
            )
        if path.is_symlink():
            raise RuntimeError(
                f"{path} is a symlink, which would break offline "
                "execution. Re-run this script in an environment "
                "where save_pretrained writes real files."
            )

    if not any((target_dir / w).is_file() for w in weights_options):
        raise RuntimeError(
            f"No model weights file ({' or '.join(weights_options)}) "
            f"was created in {target_dir}."
        )

    # Reconstruction round-trip: prove the saved artifacts are not
    # just present but actually loadable in offline mode. This is the
    # check that prevents the "files exist but processor preprocesses
    # incorrectly" failure mode at training time.
    target_str = str(target_dir)
    try:
        AutoImageProcessor.from_pretrained(
            target_str, local_files_only=True
        )
    except Exception as exc:
        raise RuntimeError(
            f"AutoImageProcessor failed to reconstruct from {target_dir} "
            f"with local_files_only=True: {exc}. The download is "
            "incomplete or corrupt."
        ) from exc

    try:
        AutoModel.from_pretrained(target_str, local_files_only=True)
    except Exception as exc:
        raise RuntimeError(
            f"AutoModel failed to reconstruct from {target_dir} "
            f"with local_files_only=True: {exc}. The download is "
            "incomplete or corrupt."
        ) from exc


def download_mobilenet_v3_small(
    target_path: Path = MOBILENET_WEIGHTS_PATH,
) -> None:
    """Fetch MobileNetV3-Small (ImageNet V1) weights and save them locally.

    The torchvision auto-download path stores weights under
    ``~/.cache/torch/hub/checkpoints/``, which would silently violate
    the offline-first contract at training/inference time. This helper
    downloads once, then writes the ``state_dict()`` as a real file
    under :data:`~garment_classifier.config.MOBILENET_WEIGHTS_PATH`.
    Subsequent runs construct the architecture with ``weights=None``
    and ``load_state_dict`` from this file.

    The V1 weight variant is pinned deliberately. V2 uses a different
    training recipe whose normalization defaults can subtly disagree
    with DINOv2's image processor; pinning V1 keeps teacher / student
    preprocessing byte-equivalent for distillation.

    Args:
        target_path: Destination ``.pth`` file. Defaults to
            :data:`~garment_classifier.config.MOBILENET_WEIGHTS_PATH`.

    Raises:
        OSError: If the destination cannot be created or written to.
        RuntimeError: If the saved file fails the round-trip
            reconstruction check.
    """
    target_path = Path(target_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Downloading MobileNetV3-Small (IMAGENET1K_V1) weights ..."
    )
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
    model = mobilenet_v3_small(weights=weights)
    torch.save(model.state_dict(), str(target_path))
    logger.info("Saved MobileNetV3-Small state dict to %s", target_path)

    _verify_mobilenet_completeness(target_path)
    logger.info(
        "MobileNetV3-Small weights are present at %s and ready for "
        "offline use.",
        target_path,
    )


def _verify_mobilenet_completeness(target_path: Path) -> None:
    """Round-trip-load the saved state dict to prove it is usable.

    Mirrors the philosophy of :func:`_verify_offline_completeness`:
    file-presence is necessary but not sufficient. We construct a
    fresh ``mobilenet_v3_small(weights=None)`` and call
    ``load_state_dict`` on the saved file; only a successful strict
    load proves the saved artifact will work in air-gapped contexts.
    """
    if not target_path.is_file():
        raise RuntimeError(
            f"Expected MobileNet weights file {target_path} was not "
            "created. The download appears incomplete."
        )
    if target_path.is_symlink():
        raise RuntimeError(
            f"{target_path} is a symlink, which would break offline "
            "execution. Re-run this script in an environment where "
            "torch.save writes real files."
        )
    try:
        state_dict = torch.load(
            str(target_path),
            map_location="cpu",
            weights_only=True,
        )
    except TypeError:
        # Older torch without ``weights_only`` keyword.
        state_dict = torch.load(str(target_path), map_location="cpu")
    except Exception as exc:
        raise RuntimeError(
            f"Failed to torch.load {target_path}: {exc}. The download "
            "is incomplete or corrupt."
        ) from exc

    fresh_model = mobilenet_v3_small(weights=None)
    try:
        fresh_model.load_state_dict(state_dict, strict=True)
    except Exception as exc:
        raise RuntimeError(
            f"MobileNetV3-Small failed strict load_state_dict from "
            f"{target_path}: {exc}. The saved file does not match the "
            "current torchvision MobileNet_V3_Small architecture."
        ) from exc


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Download DINOv2 + MobileNetV3-Small weights to the local "
            "weights/ directory. This is the only script in the "
            "project that touches the network."
        ),
    )
    parser.add_argument(
        "--target-dir",
        type=Path,
        default=DINOV2_DIR,
        help=(
            "Destination directory for the saved DINOv2 model + "
            f"processor. Defaults to {DINOV2_DIR}."
        ),
    )
    parser.add_argument(
        "--mobilenet-target-path",
        type=Path,
        default=MOBILENET_WEIGHTS_PATH,
        help=(
            "Destination .pth file for the MobileNetV3-Small "
            f"state dict. Defaults to {MOBILENET_WEIGHTS_PATH}."
        ),
    )
    parser.add_argument(
        "--skip-dinov2",
        action="store_true",
        help="Skip the DINOv2 download (useful when only refreshing MobileNet).",
    )
    parser.add_argument(
        "--skip-mobilenet",
        action="store_true",
        help="Skip the MobileNetV3-Small download (preserves v1.0.0 behavior).",
    )
    return parser


def main(argv: "list[str] | None" = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = _build_parser().parse_args(argv)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    if not args.skip_dinov2:
        download_dinov2(args.target_dir)
    if not args.skip_mobilenet:
        MOBILENET_WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
        download_mobilenet_v3_small(args.mobilenet_target_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
