"""CLI entry points for the v1.1.0 student / distillation training paths.

Two console scripts live here, both registered in ``setup.py``:

* ``garment-train-lightweight`` -> :func:`main_lightweight`. Trains a
  :class:`LightweightModel` directly on tops/bottoms (Task 1 of the
  supervisor brief).
* ``garment-train-distillation`` -> :func:`main_distillation`. Trains
  the same student via knowledge distillation from a frozen DINO
  teacher (Task 3, the main task).

This module is intentionally separate from
:mod:`garment_classifier.cli` so that v1.0.0's CLI is bit-for-bit
unchanged. The shared dataset-construction helpers
(:func:`_preflight_check_data`, :func:`_build_train_val_split`) are
small reimplementations rather than imports from ``cli.py`` -- the
CLI module is where v1.0.0's flag contract lives, and importing into
it (or modifying it) would risk breaking that contract.

Defaults are pulled from :mod:`garment_classifier.config` at parse
time so a config edit propagates without touching this file.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional, Tuple

from garment_classifier import config
from garment_classifier.api import GarmentInference
from garment_classifier.dataset import FashionDataset, train_val_split
from garment_classifier.distillation import DistillationConfig
from garment_classifier.lightweight_model import LightweightModel
from garment_classifier.lightweight_trainer import LightweightTrainer


logger = logging.getLogger("garment-train-lightweight")

_MIN_IMAGE_COUNT = 100


# ---------------------------------------------------------------------------
# Shared helpers (small reimplementations, not imports from cli.py)
# ---------------------------------------------------------------------------


def _preflight_check_data(styles_csv: Path, images_dir: Path) -> None:
    """Cheap path/population checks before any expensive work begins.

    Mirrors :func:`garment_classifier.cli._preflight_check_data` -- we
    deliberately do not import it (one-way dependency rule for v1.1.0
    modules). The check is small enough that duplication is cheaper
    than coupling.
    """
    if not styles_csv.is_file():
        raise FileNotFoundError(
            f"styles.csv not found at {styles_csv}. The Fashion "
            "Product Images dataset must be placed under ./data/."
        )
    if not images_dir.is_dir():
        raise FileNotFoundError(
            f"Images directory not found at {images_dir}."
        )
    jpg_count = sum(
        1
        for entry in images_dir.iterdir()
        if entry.suffix.lower() == ".jpg" and entry.is_file()
    )
    if jpg_count < _MIN_IMAGE_COUNT:
        raise RuntimeError(
            f"Images directory {images_dir} contains only {jpg_count} "
            f"JPEG files (expected at least {_MIN_IMAGE_COUNT})."
        )


def _build_train_val_split(
    styles_csv: Path,
    images_dir: Path,
    train_fraction: float,
    seed: int,
    no_cache: bool,
) -> Tuple[FashionDataset, FashionDataset]:
    """Construct + stratify-split the Fashion dataset.

    The cloth-merge code path (v1.0.0 refinement) is intentionally
    omitted from v1.1.0 entry points -- the supervisor brief asks to
    keep the new pipeline simple, and merging is orthogonal to the
    distillation experiment.
    """
    fashion = FashionDataset(
        styles_csv=styles_csv,
        images_dir=images_dir,
        use_cache=not no_cache,
    )
    logger.info(
        "Fashion dataset: %d samples, class_counts=%s",
        len(fashion),
        fashion.class_counts,
    )
    train, val = train_val_split(
        fashion, train_fraction=train_fraction, seed=seed
    )
    logger.info(
        "Split: train=%d (counts=%s)  val=%d (counts=%s)",
        len(train),
        train.class_counts,
        len(val),
        val.class_counts,
    )
    return train, val


def _add_common_training_flags(parser: argparse.ArgumentParser) -> None:
    """Add the subset of flags shared by both lightweight and distillation."""
    parser.add_argument(
        "--epochs", type=int, default=config.NUM_EPOCHS,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--batch-size", type=int, default=config.BATCH_SIZE,
    )
    parser.add_argument(
        "--learning-rate", type=float, default=config.LEARNING_RATE,
    )
    parser.add_argument(
        "--weight-decay", type=float, default=config.WEIGHT_DECAY,
    )
    parser.add_argument(
        "--num-workers", type=int, default=config.NUM_WORKERS,
    )
    parser.add_argument(
        "--seed", type=int, default=config.RANDOM_SEED,
    )
    parser.add_argument(
        "--train-fraction", type=float, default=config.TRAIN_VAL_SPLIT,
    )
    parser.add_argument(
        "--styles-csv", type=Path, default=config.STYLES_CSV,
    )
    parser.add_argument(
        "--images-dir", type=Path, default=config.IMAGES_DIR,
    )
    parser.add_argument(
        "--no-cache", action="store_true",
        help="Disable the dataset's validated-index disk cache.",
    )
    parser.add_argument(
        "--metrics-log", type=Path,
        help=(
            "Where to write the per-epoch metrics CSV. Default differs "
            "between the lightweight and distillation entry points."
        ),
    )
    parser.add_argument(
        "--save-optimizer-state", action="store_true",
        help="Include optimizer state in the checkpoint.",
    )
    parser.add_argument(
        "--min-per-class-f1", type=float, default=config.MIN_PER_CLASS_F1,
        help="End-of-training F1 floor per class (collapse detection).",
    )
    parser.add_argument(
        "--log-level", type=str, default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
    )


# ---------------------------------------------------------------------------
# Lightweight (Task 1) entry point
# ---------------------------------------------------------------------------


def _build_lightweight_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="garment-train-lightweight",
        description=(
            "Train MobileNetV3-Small directly on tops/bottoms "
            "(v1.1.0 lightweight baseline)."
        ),
    )
    _add_common_training_flags(parser)
    parser.add_argument(
        "--checkpoint-path", type=Path,
        default=config.LIGHTWEIGHT_CHECKPOINT_PATH,
        help="Where to save the trained student checkpoint.",
    )
    parser.add_argument(
        "--mobilenet-weights", type=Path,
        default=config.MOBILENET_WEIGHTS_PATH,
        help=(
            "Path to the local MobileNetV3-Small ImageNet state dict. "
            "Populate via `python scripts/download_assets.py`."
        ),
    )
    return parser


def main_lightweight(argv: Optional[List[str]] = None) -> int:
    """Entry point for ``garment-train-lightweight``."""
    args = _build_lightweight_parser().parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    config.set_seed(args.seed)
    _preflight_check_data(args.styles_csv, args.images_dir)

    train_dataset, val_dataset = _build_train_val_split(
        styles_csv=args.styles_csv,
        images_dir=args.images_dir,
        train_fraction=args.train_fraction,
        seed=args.seed,
        no_cache=args.no_cache,
    )

    logger.info("Constructing LightweightModel ...")
    model = LightweightModel(weights_path=args.mobilenet_weights)

    metrics_log = args.metrics_log or (
        config.RESULTS_DIR / "metrics_log_lightweight.csv"
    )
    confusion_matrix_path = (
        config.RESULTS_DIR / "confusion_matrix_lightweight.json"
    )

    trainer = LightweightTrainer(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        teacher=None,
        distillation=None,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        num_workers=args.num_workers,
        metrics_log_path=metrics_log,
        confusion_matrix_path=confusion_matrix_path,
        checkpoint_path=args.checkpoint_path,
        save_optimizer_state=args.save_optimizer_state,
        min_per_class_f1=args.min_per_class_f1,
    )
    trainer.fit()
    logger.info("Training complete. Checkpoint at %s", args.checkpoint_path)
    return 0


# ---------------------------------------------------------------------------
# Distillation (Task 3) entry point
# ---------------------------------------------------------------------------


def _build_distillation_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="garment-train-distillation",
        description=(
            "Distill a frozen DINOv2 teacher into a MobileNetV3-Small "
            "student (v1.1.0 main task)."
        ),
    )
    _add_common_training_flags(parser)
    parser.add_argument(
        "--checkpoint-path", type=Path,
        default=config.DISTILLED_CHECKPOINT_PATH,
        help="Where to save the trained student checkpoint.",
    )
    parser.add_argument(
        "--mobilenet-weights", type=Path,
        default=config.MOBILENET_WEIGHTS_PATH,
        help="Path to the local MobileNetV3-Small ImageNet state dict.",
    )
    parser.add_argument(
        "--teacher-checkpoint", type=Path, required=True,
        help=(
            "Path to a v1.0.0 DINOv2+LoRA checkpoint to use as the "
            "teacher (e.g. weights/checkpoint.pt)."
        ),
    )
    parser.add_argument(
        "--temperature", type=float,
        default=config.DISTILLATION_TEMPERATURE,
        help="KD softmax temperature T (must be > 0).",
    )
    parser.add_argument(
        "--alpha", type=float, default=config.DISTILLATION_ALPHA,
        help="CE/KL mixing weight in [0, 1] (alpha on CE).",
    )
    return parser


def main_distillation(argv: Optional[List[str]] = None) -> int:
    """Entry point for ``garment-train-distillation``."""
    args = _build_distillation_parser().parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    config.set_seed(args.seed)
    _preflight_check_data(args.styles_csv, args.images_dir)

    train_dataset, val_dataset = _build_train_val_split(
        styles_csv=args.styles_csv,
        images_dir=args.images_dir,
        train_fraction=args.train_fraction,
        seed=args.seed,
        no_cache=args.no_cache,
    )

    # Construct the validated DistillationConfig BEFORE any model
    # work, so an out-of-range temperature/alpha aborts immediately.
    distillation = DistillationConfig(
        temperature=args.temperature, alpha=args.alpha
    )
    logger.info(
        "Distillation hyperparameters: T=%.3f, alpha=%.3f",
        distillation.temperature,
        distillation.alpha,
    )

    # Load the teacher via GarmentInference. This inherits the v1.0.0
    # triple-anchor label-map validation for free, ensuring a
    # label-swapped teacher cannot silently corrupt distillation.
    logger.info("Loading teacher from %s ...", args.teacher_checkpoint)
    teacher_infer = GarmentInference(args.teacher_checkpoint)
    teacher = teacher_infer.model
    teacher.eval()

    logger.info("Constructing student LightweightModel ...")
    student = LightweightModel(weights_path=args.mobilenet_weights)

    metrics_log = args.metrics_log or (
        config.RESULTS_DIR / "metrics_log_distilled.csv"
    )
    confusion_matrix_path = (
        config.RESULTS_DIR / "confusion_matrix_distilled.json"
    )

    trainer = LightweightTrainer(
        model=student,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        teacher=teacher,
        distillation=distillation,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        num_workers=args.num_workers,
        metrics_log_path=metrics_log,
        confusion_matrix_path=confusion_matrix_path,
        checkpoint_path=args.checkpoint_path,
        save_optimizer_state=args.save_optimizer_state,
        min_per_class_f1=args.min_per_class_f1,
    )
    trainer.fit()
    logger.info(
        "Distillation training complete. Checkpoint at %s",
        args.checkpoint_path,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    # ``python -m garment_classifier.lightweight_cli ...`` is not the
    # primary entry path, but supporting it costs nothing and matches
    # v1.0.0's cli.py.
    sys.exit(main_lightweight())
