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

from transformers import AutoImageProcessor, AutoModel

from garment_classifier.config import DINOV2_DIR, DINOV2_MODEL_ID, WEIGHTS_DIR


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


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Download DINOv2 weights to the local weights/ directory. "
            "This is the only script in the project that touches the "
            "network."
        ),
    )
    parser.add_argument(
        "--target-dir",
        type=Path,
        default=DINOV2_DIR,
        help=(
            "Destination directory for the saved model + processor. "
            f"Defaults to {DINOV2_DIR}."
        ),
    )
    return parser


def main(argv: "list[str] | None" = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = _build_parser().parse_args(argv)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    download_dinov2(args.target_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
