"""Command-line entry point for training the garment classifier.

This module is the **single source of truth** for training
orchestration. It is the target of the ``garment-train`` console
script declared in ``setup.py``, and it is also imported (without
modification) by ``scripts/run_training.py`` for users who prefer
to run the training without installing the package.

Execution contract
------------------

* :func:`main` accepts ``argv`` and returns an ``int`` exit code.
* :func:`main` performs **all** orchestration; no logic lives in
  ``scripts/run_training.py``.
* Process-exit translation (``sys.exit(main())``) lives only at
  real entry-point boundaries: this module's ``__main__`` block
  (for ``python -m garment_classifier.cli``) and
  ``scripts/run_training.py`` (for direct script invocation).
  Both blocks are intentionally identical -- they delegate, they do
  not add behavior.
* Unhandled exceptions raised inside :func:`main` propagate as
  Python tracebacks; we do not swallow them. ``argparse`` errors
  exit with code 2 (its default).

CLI flags override the corresponding defaults in
:mod:`garment_classifier.config`; flags not passed inherit the
config-level value (refinement #14).

Usage:
    garment-train --epochs 5 --batch-size 32
    garment-train --epochs 1 --batch-size 8 --num-workers 0   # smoke test
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from garment_classifier import config
from garment_classifier.cloth_dataset import ClothDataset
from garment_classifier.dataset import FashionDataset, train_val_split
from garment_classifier.merged_dataset import MergedDataset, build_merged_splits
from garment_classifier.model import GarmentModel
from garment_classifier.trainer import Trainer


logger = logging.getLogger("garment-train")

# Minimum number of JPEGs we require before considering the images
# directory plausibly populated. Catches the common "user pointed at
# the wrong folder" mistake without false-positiving on tiny test
# fixtures the user might add.
_MIN_IMAGE_COUNT = 100


def _preflight_check_data(styles_csv: Path, images_dir: Path) -> None:
    """Validate dataset layout BEFORE any expensive work begins.

    Performs the cheap, fast checks that would otherwise fail later
    inside :class:`FashionDataset.__init__` with stack traces deeper
    than necessary. Producing a single, clear, early error keeps the
    CLI's failure modes obvious.

    Args:
        styles_csv: Expected path to the dataset metadata CSV.
        images_dir: Expected path to the directory of ``<id>.jpg`` files.

    Raises:
        FileNotFoundError: If ``styles_csv`` is not a file or
            ``images_dir`` is not a directory.
        RuntimeError: If ``images_dir`` contains fewer than
            :data:`_MIN_IMAGE_COUNT` JPEG files (almost certainly the
            wrong directory).
    """
    if not styles_csv.is_file():
        raise FileNotFoundError(
            f"styles.csv not found at {styles_csv}. The Fashion "
            "Product Images dataset must be placed under ./data/ "
            "manually (see scripts/download_assets.py header for the "
            "required layout)."
        )
    if not images_dir.is_dir():
        raise FileNotFoundError(
            f"Images directory not found at {images_dir}. Expected "
            "to find <id>.jpg files there."
        )
    jpg_count = sum(
        1
        for entry in images_dir.iterdir()
        if entry.suffix.lower() == ".jpg" and entry.is_file()
    )
    if jpg_count < _MIN_IMAGE_COUNT:
        raise RuntimeError(
            f"Images directory {images_dir} contains only {jpg_count} "
            f"JPEG files (expected at least {_MIN_IMAGE_COUNT}). "
            "This usually means the dataset path is wrong or the "
            "extraction step did not complete."
        )
    logger.info(
        "Preflight: %s OK (%d JPEGs in %s)",
        styles_csv,
        jpg_count,
        images_dir,
    )


def _build_parser() -> argparse.ArgumentParser:
    """Construct the CLI parser with config-derived defaults.

    Defaults are pulled from :mod:`garment_classifier.config` at parse
    time so a config edit propagates without touching this file.
    Explicit CLI flags override them.
    """
    parser = argparse.ArgumentParser(
        prog="garment-train",
        description=(
            "Train the DINOv2 + LoRA garment classifier on the "
            "Fashion Product Images dataset. All weights and data are "
            "loaded strictly from local paths."
        ),
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=config.NUM_EPOCHS,
        help=f"Number of training epochs. Default: {config.NUM_EPOCHS}.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=config.BATCH_SIZE,
        help=f"Per-step batch size. Default: {config.BATCH_SIZE}.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=config.LEARNING_RATE,
        help=f"AdamW learning rate. Default: {config.LEARNING_RATE}.",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=config.WEIGHT_DECAY,
        help=f"AdamW weight decay. Default: {config.WEIGHT_DECAY}.",
    )
    parser.add_argument(
        "--lora-rank",
        type=int,
        default=config.LORA_RANK,
        help=f"LoRA rank r. Default: {config.LORA_RANK}.",
    )
    parser.add_argument(
        "--lora-alpha",
        type=int,
        default=config.LORA_ALPHA,
        help=f"LoRA alpha. Default: {config.LORA_ALPHA}.",
    )
    parser.add_argument(
        "--lora-dropout",
        type=float,
        default=config.LORA_DROPOUT,
        help=f"LoRA dropout. Default: {config.LORA_DROPOUT}.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=config.NUM_WORKERS,
        help=(
            "DataLoader worker processes. "
            f"Default: {config.NUM_WORKERS}."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=config.RANDOM_SEED,
        help=f"Random seed. Default: {config.RANDOM_SEED}.",
    )
    parser.add_argument(
        "--train-fraction",
        type=float,
        default=config.TRAIN_VAL_SPLIT,
        help=(
            "Fraction of samples assigned to the training split. "
            f"Default: {config.TRAIN_VAL_SPLIT}."
        ),
    )
    parser.add_argument(
        "--styles-csv",
        type=Path,
        default=config.STYLES_CSV,
        help=f"Path to styles.csv. Default: {config.STYLES_CSV}.",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=config.IMAGES_DIR,
        help=f"Path to the images directory. Default: {config.IMAGES_DIR}.",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=config.CHECKPOINT_PATH,
        help=(
            "Where to write the trained checkpoint. "
            f"Default: {config.CHECKPOINT_PATH}."
        ),
    )
    parser.add_argument(
        "--metrics-log",
        type=Path,
        default=config.METRICS_LOG,
        help=(
            "Where to write metrics_log.csv. "
            f"Default: {config.METRICS_LOG}."
        ),
    )
    parser.add_argument(
        "--confusion-matrix-path",
        type=Path,
        default=config.CONFUSION_MATRIX_PATH,
        help=(
            "Where to write the final confusion matrix JSON. "
            f"Default: {config.CONFUSION_MATRIX_PATH}."
        ),
    )
    parser.add_argument(
        "--save-confusion-matrix-per-epoch",
        action="store_true",
        help=(
            "Also save confusion_matrix_epoch_{n}.json after each "
            "epoch (in addition to the final matrix). Off by default."
        ),
    )
    parser.add_argument(
        "--save-optimizer-state",
        action="store_true",
        help=(
            "Include the optimizer state_dict in the checkpoint, "
            "enabling resume. Off by default to keep checkpoints small."
        ),
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help=(
            "Disable the dataset's validated-index cache. Useful when "
            "the underlying images are mutated in place."
        ),
    )

    # -- New-data (cloth) integration --------------------------------
    parser.add_argument(
        "--cloth-json",
        type=Path,
        default=None,
        help=(
            "Optional path to a VITON-HD-style tagged JSON. When "
            "supplied, the cloth dataset is merged into training. "
            "Defaults to None (disabled). To enable with the standard "
            f"layout, pass {config.CLOTH_JSON}."
        ),
    )
    parser.add_argument(
        "--cloth-images-dir",
        type=Path,
        default=config.CLOTH_IMAGES_DIR,
        help=(
            f"Cloth images directory. Default: {config.CLOTH_IMAGES_DIR}."
        ),
    )
    parser.add_argument(
        "--max-new-data-fraction",
        type=float,
        default=config.MAX_NEW_DATA_FRACTION,
        help=(
            "Upper bound on the cloth dataset's share of the merged "
            f"training set. Default: {config.MAX_NEW_DATA_FRACTION}."
        ),
    )
    parser.add_argument(
        "--max-top-bottom-ratio",
        type=float,
        default=None,
        help=(
            "Upper bound on the merged train top:bottom ratio. "
            "Default: the existing fashion train ratio (i.e., the "
            "merged set may not be more imbalanced than the original; "
            "improvement is allowed)."
        ),
    )

    # -- Checkpoint resume (refinement, not retraining) -------------
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help=(
            "Optional path to an existing checkpoint. When supplied, "
            "the model loads its LoRA adapter and classification-head "
            "state from the checkpoint before training begins, so the "
            "run refines existing weights rather than retraining from "
            "scratch. The checkpoint's model_config must match the "
            "current CLI hyperparameters exactly."
        ),
    )
    parser.add_argument(
        "--min-per-class-f1",
        type=float,
        default=config.MIN_PER_CLASS_F1,
        help=(
            "Minority-class F1 floor enforced at end-of-training. If "
            "any class's final val F1 is below this, training fails "
            f"explicitly. Default: {config.MIN_PER_CLASS_F1}."
        ),
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity. Default: INFO.",
    )
    return parser


def main(argv: Optional["list[str]"] = None) -> int:
    """Parse args, build everything, and run training to completion.

    Returns:
        int: Process exit code (0 on success, non-zero on failure).
    """
    args = _build_parser().parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    # Seed BEFORE constructing the dataset so the stratified split and
    # any RNG-driven model init are reproducible.
    config.set_seed(args.seed)

    # Preflight: verify dataset paths AND a minimum sample population
    # before doing anything expensive (model construction is slow;
    # downloading + indexing JPEGs is slow). A clear early failure
    # is much better than a confusing one halfway through dataset
    # validation.
    _preflight_check_data(args.styles_csv, args.images_dir)

    logger.info("Building fashion dataset from %s", args.styles_csv)
    fashion_dataset = FashionDataset(
        styles_csv=args.styles_csv,
        images_dir=args.images_dir,
        use_cache=not args.no_cache,
    )
    logger.info(
        "Fashion dataset: %d samples, class_counts=%s",
        len(fashion_dataset),
        fashion_dataset.class_counts,
    )

    if args.cloth_json is not None:
        logger.info("Building cloth dataset from %s", args.cloth_json)
        cloth_dataset = ClothDataset(
            json_path=args.cloth_json,
            images_dir=args.cloth_images_dir,
            use_cache=not args.no_cache,
        )
        logger.info(
            "Cloth dataset: %d samples, class_counts=%s",
            len(cloth_dataset),
            cloth_dataset.class_counts,
        )

        train_dataset, val_dataset = build_merged_splits(
            fashion_dataset=fashion_dataset,
            cloth_dataset=cloth_dataset,
            train_fraction=args.train_fraction,
            seed=args.seed,
            max_new_fraction=args.max_new_data_fraction,
            max_top_bottom_ratio=args.max_top_bottom_ratio,
        )
    else:
        train_dataset, val_dataset = train_val_split(
            fashion_dataset,
            train_fraction=args.train_fraction,
            seed=args.seed,
        )

    logger.info(
        "Final split: train=%d (counts=%s)  val=%d (counts=%s)",
        len(train_dataset),
        train_dataset.class_counts,
        len(val_dataset),
        val_dataset.class_counts,
    )

    # -- Model construction (refinement-aware) -----------------------
    resume_ckpt: "Dict[str, Any] | None" = None
    if args.resume_from is not None:
        resume_ckpt = _load_and_validate_resume_checkpoint(
            args.resume_from,
            cli_lora_rank=args.lora_rank,
            cli_lora_alpha=args.lora_alpha,
            cli_lora_dropout=args.lora_dropout,
        )
        logger.info(
            "Resuming from %s (model_config=%s)",
            args.resume_from,
            resume_ckpt["model_config"],
        )

    logger.info("Constructing GarmentModel ...")
    model = GarmentModel(
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )

    if resume_ckpt is not None:
        model.load_lora_state_dict(resume_ckpt["lora_state_dict"])
        model.load_head_state_dict(resume_ckpt["head_state_dict"])
        logger.info(
            "Loaded LoRA + head state from %s. Refinement mode active.",
            args.resume_from,
        )

    trainable_count = sum(p.numel() for p in model.trainable_parameters())
    logger.info("Model trainable parameter count: %d", trainable_count)

    trainer = Trainer(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        num_workers=args.num_workers,
        metrics_log_path=args.metrics_log,
        confusion_matrix_path=args.confusion_matrix_path,
        checkpoint_path=args.checkpoint_path,
        save_confusion_matrix_per_epoch=args.save_confusion_matrix_per_epoch,
        save_optimizer_state=args.save_optimizer_state,
        min_per_class_f1=args.min_per_class_f1,
    )

    trainer.fit()
    logger.info("Training complete. Checkpoint at %s", args.checkpoint_path)
    return 0


def _load_and_validate_resume_checkpoint(
    path: Path,
    cli_lora_rank: int,
    cli_lora_alpha: int,
    cli_lora_dropout: float,
) -> Dict[str, Any]:
    """Load a checkpoint for refinement and verify architecture match.

    Refuses to load if any CLI-supplied LoRA hyperparameter differs
    from the checkpoint's ``model_config``. Continuing through a
    mismatch would cause ``GarmentModel.load_lora_state_dict`` to
    raise on key mismatch downstream, but failing here gives the
    user a clear, actionable error BEFORE any heavy work happens.

    Args:
        path: Checkpoint file path.
        cli_lora_rank: ``--lora-rank`` from the CLI.
        cli_lora_alpha: ``--lora-alpha`` from the CLI.
        cli_lora_dropout: ``--lora-dropout`` from the CLI.

    Returns:
        dict: The loaded checkpoint payload.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        RuntimeError: If the checkpoint is missing required keys or
            if the CLI hyperparameters disagree with ``model_config``.
    """
    if not path.is_file():
        raise FileNotFoundError(
            f"--resume-from checkpoint not found at {path}."
        )

    # Prefer safe deserialization; fall back only if unavailable.
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    except (TypeError, Exception) as exc:  # noqa: BLE001
        logger.warning(
            "Safe resume load failed (%s); falling back to "
            "weights_only=False. Only safe for trusted local files.",
            exc,
        )
        ckpt = torch.load(path, map_location="cpu", weights_only=False)

    required = {"lora_state_dict", "head_state_dict", "model_config"}
    missing = [k for k in required if k not in ckpt]
    if missing:
        raise RuntimeError(
            f"Resume checkpoint at {path} missing keys: {missing}."
        )

    mc = ckpt["model_config"]
    mismatches = []
    for key, cli_val in (
        ("lora_rank", cli_lora_rank),
        ("lora_alpha", cli_lora_alpha),
        ("lora_dropout", cli_lora_dropout),
    ):
        if mc.get(key) != cli_val:
            mismatches.append((key, mc.get(key), cli_val))
    if mismatches:
        details = ", ".join(
            f"{k}: checkpoint={c}, cli={v}" for k, c, v in mismatches
        )
        raise RuntimeError(
            f"--resume-from hyperparameter mismatch ({details}). "
            "Refinement requires the new run to use the same LoRA "
            "architecture as the checkpoint. Either rerun with "
            "matching CLI flags, or omit --resume-from to train "
            "from scratch with the new settings."
        )
    return ckpt


if __name__ == "__main__":
    sys.exit(main())
