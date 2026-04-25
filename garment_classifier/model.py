"""DINOv2 backbone + LoRA + classification head.

This module defines :class:`GarmentModel`, the only PyTorch ``nn.Module``
exposed by the library. The model:

1. Loads ``facebook/dinov2-large`` strictly from local weights in
   :data:`garment_classifier.config.DINOV2_DIR`.
2. Verifies that the configured LoRA target modules (e.g. ``"qkv"``)
   actually exist inside the backbone *before* wrapping it with PEFT.
3. Wraps the backbone with :func:`peft.get_peft_model` to inject LoRA
   adapters into attention projections.
4. Freezes every base-model parameter; only LoRA adapter parameters and
   the classification head remain trainable.
5. Asserts post-wrap invariants: at least one trainable parameter
   exists and at least one of those parameters carries the ``lora_``
   name marker (silent LoRA no-ops are impossible).
6. On forward, extracts the CLS-token embedding from
   ``last_hidden_state[:, 0]`` and feeds it through a small fully
   connected head to produce binary logits.

The order of operations (load -> verify targets -> apply LoRA -> freeze
base -> verify LoRA active) is deliberate and must not be changed: any
other ordering can silently produce a model with zero trainable
adapters.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModel

from garment_classifier.config import (
    DINOV2_DIR,
    HEAD_DROPOUT,
    HEAD_HIDDEN_DIM,
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_RANK,
    LORA_TARGET_MODULES,
    NUM_CLASSES,
)


class GarmentModel(nn.Module):
    """DINOv2-large backbone with LoRA adapters and a binary head.

    Args:
        num_classes: Number of output logits. Defaults to
            :data:`~garment_classifier.config.NUM_CLASSES`.
        lora_rank: Rank ``r`` of the LoRA decomposition.
        lora_alpha: LoRA scaling factor (``alpha``).
        lora_dropout: Dropout applied inside LoRA layers.
        target_modules: List of module-name suffixes that LoRA should
            wrap. Defaults to
            :data:`~garment_classifier.config.LORA_TARGET_MODULES`
            (``["qkv"]`` for DINOv2's fused attention projections).
        head_hidden_dim: Hidden width of the classification head's
            intermediate layer.
        head_dropout: Dropout probability inside the classification head.

    Raises:
        FileNotFoundError: If the local DINOv2 directory or its
            required files (``config.json`` and one of
            ``model.safetensors`` / ``pytorch_model.bin``) are missing.
        RuntimeError: If any configured target module is not present in
            the backbone, if PEFT produced zero trainable parameters,
            or if no LoRA-marked parameter is trainable after wrapping.
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        lora_rank: int = LORA_RANK,
        lora_alpha: int = LORA_ALPHA,
        lora_dropout: float = LORA_DROPOUT,
        target_modules: Optional[List[str]] = None,
        head_hidden_dim: int = HEAD_HIDDEN_DIM,
        head_dropout: float = HEAD_DROPOUT,
    ) -> None:
        super().__init__()
        target_modules = list(target_modules or LORA_TARGET_MODULES)

        # Range validation on user-overridable hyperparameters. These
        # raise BEFORE any weights are loaded so the failure is fast
        # and obvious. Defends against, e.g., negative ranks or a
        # dropout >= 1.0 typo at the CLI boundary.
        if num_classes < 2:
            raise ValueError(
                f"num_classes must be >= 2; got {num_classes}."
            )
        if lora_rank < 1:
            raise ValueError(
                f"lora_rank must be a positive integer; got {lora_rank}."
            )
        if lora_alpha < 1:
            raise ValueError(
                f"lora_alpha must be a positive integer; got {lora_alpha}."
            )
        if not 0.0 <= lora_dropout < 1.0:
            raise ValueError(
                f"lora_dropout must be in [0.0, 1.0); got {lora_dropout}."
            )
        if head_hidden_dim < 1:
            raise ValueError(
                f"head_hidden_dim must be a positive integer; "
                f"got {head_hidden_dim}."
            )
        if not 0.0 <= head_dropout < 1.0:
            raise ValueError(
                f"head_dropout must be in [0.0, 1.0); got {head_dropout}."
            )
        if not target_modules:
            raise ValueError(
                "target_modules must be a non-empty list of leaf "
                "module names that LoRA should wrap."
            )

        # Step 1: load backbone from local weights only.
        backbone = self._load_local_backbone()

        # Capture hidden size BEFORE the peft wrap; reaching ``.config``
        # through the PeftModel wrapper is fragile across peft versions.
        hidden_size: int = int(backbone.config.hidden_size)

        # Step 2: verify target modules actually exist in the backbone.
        # A typo here would cause peft to silently wrap nothing.
        self._assert_target_modules_present(backbone, target_modules)

        # Capture the EXPECTED number of LoRA injection sites BEFORE
        # wrapping. This is the ground truth that ``_assert_lora_active``
        # validates against -- counting trainable params is not enough,
        # because partial injection (only some attention blocks wrapped)
        # would still leave many trainable params and still pass a
        # name-contains-``lora_`` check.
        expected_lora_sites = self._count_target_sites(
            backbone, target_modules
        )
        if expected_lora_sites == 0:
            # Defensive: ``_assert_target_modules_present`` should have
            # already raised, but guard against any edge case where the
            # leaf-name set check passes with zero actual sites.
            raise RuntimeError(
                "Computed zero LoRA target sites in the backbone "
                f"despite {target_modules} being present. Refusing to "
                "proceed."
            )

        # Step 3: apply LoRA.
        lora_config = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
            bias="none",
            task_type=TaskType.FEATURE_EXTRACTION,
        )
        self.backbone = get_peft_model(backbone, lora_config)

        # Step 4: freeze every non-LoRA parameter in the backbone.
        # The classification head is added afterwards and stays trainable.
        self._freeze_non_lora_params(self.backbone)

        # Step 5: post-wrap invariants. Catch silent no-ops AND partial
        # injection before training begins.
        self._assert_lora_active(
            self.backbone, expected_sites=expected_lora_sites
        )

        # Step 6: classification head -- runs on the CLS token embedding.
        self.head: nn.Module = nn.Sequential(
            nn.Linear(hidden_size, head_hidden_dim),
            nn.GELU(),
            nn.Dropout(head_dropout),
            nn.Linear(head_hidden_dim, num_classes),
        )

        # Snapshot of the model-shaping hyperparameters; persisted with
        # the checkpoint so inference can rebuild an identical module.
        self._model_config: Dict[str, Any] = {
            "lora_rank": lora_rank,
            "lora_alpha": lora_alpha,
            "lora_dropout": lora_dropout,
            "target_modules": target_modules,
            "num_classes": num_classes,
            "head_hidden_dim": head_hidden_dim,
            "head_dropout": head_dropout,
            "backbone_hidden_size": hidden_size,
        }

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Compute classification logits.

        Args:
            pixel_values: Float tensor of shape ``(B, 3, H, W)`` already
                preprocessed by the shared ``AutoImageProcessor``.

        Returns:
            torch.Tensor: Logits of shape ``(B, num_classes)``.

        Raises:
            RuntimeError: If the backbone output does not contain a
                ``last_hidden_state`` attribute (unexpected upstream
                change in DINOv2 / transformers).
        """
        outputs = self.backbone(pixel_values=pixel_values, return_dict=True)
        last_hidden_state = getattr(outputs, "last_hidden_state", None)
        if last_hidden_state is None:
            raise RuntimeError(
                "DINOv2 backbone output is missing `last_hidden_state`. "
                "Cannot extract CLS token features."
            )
        cls_features = last_hidden_state[:, 0]
        return self.head(cls_features)

    # ------------------------------------------------------------------
    # Checkpoint helpers
    # ------------------------------------------------------------------

    def get_model_config(self) -> Dict[str, Any]:
        """Return the hyperparameter snapshot used to build this model.

        The returned dict is safe to embed in a checkpoint; inference
        uses it to reconstruct an identical :class:`GarmentModel`.
        """
        return dict(self._model_config)

    def lora_state_dict(self) -> Dict[str, torch.Tensor]:
        """Return only the LoRA-adapter parameters from the backbone."""
        return {
            name: tensor.detach().cpu().clone()
            for name, tensor in self.backbone.state_dict().items()
            if "lora_" in name
        }

    def head_state_dict(self) -> Dict[str, torch.Tensor]:
        """Return the classification head's parameters."""
        return {
            name: tensor.detach().cpu().clone()
            for name, tensor in self.head.state_dict().items()
        }

    def load_lora_state_dict(
        self, state_dict: Dict[str, torch.Tensor]
    ) -> None:
        """Load LoRA-adapter parameters into the backbone.

        Uses ``strict=False`` because the supplied dict intentionally
        contains only the LoRA parameter subset (base-model weights
        are unchanged on disk by design). The method nevertheless
        validates that the load was meaningful: a checkpoint whose keys
        do not match the current model would otherwise silently leave
        LoRA weights at their random initialization, producing
        unadapted backbone behavior at inference time.

        Args:
            state_dict: Mapping produced by :meth:`lora_state_dict`.

        Raises:
            RuntimeError: If the current model has no LoRA parameters,
                if no incoming key matches a LoRA parameter in the
                model, or if the incoming dict contains keys that the
                model does not recognize.
        """
        expected_lora_keys = {
            k for k in self.backbone.state_dict() if "lora_" in k
        }
        if not expected_lora_keys:
            raise RuntimeError(
                "Cannot load LoRA state: the current backbone has no "
                "LoRA parameters. Was LoRA applied during construction?"
            )
        incoming_keys = set(state_dict.keys())
        matched = expected_lora_keys & incoming_keys
        if not matched:
            sample_expected = sorted(expected_lora_keys)[:2]
            sample_incoming = sorted(incoming_keys)[:2]
            raise RuntimeError(
                "No LoRA keys in the checkpoint match the current "
                f"model. Model expects keys like {sample_expected}; "
                f"checkpoint provides {sample_incoming}. Was the "
                "checkpoint produced with different target_modules or "
                "a different LoRA rank?"
            )
        result = self.backbone.load_state_dict(state_dict, strict=False)
        if result.unexpected_keys:
            raise RuntimeError(
                "LoRA checkpoint contains keys the current model does "
                f"not recognize: {result.unexpected_keys[:5]}"
            )

    def load_head_state_dict(
        self, state_dict: Dict[str, torch.Tensor]
    ) -> None:
        """Load classification-head parameters."""
        self.head.load_state_dict(state_dict)

    def trainable_parameters(self) -> List[torch.nn.Parameter]:
        """Return every parameter with ``requires_grad=True``.

        A list (not a generator) so callers can safely iterate it
        multiple times -- e.g. count parameters for logging *and* pass
        the same collection to the optimizer.
        """
        return [p for p in self.parameters() if p.requires_grad]

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _load_local_backbone() -> nn.Module:
        """Load DINOv2 from :data:`DINOV2_DIR` with strict offline mode.

        Raises:
            FileNotFoundError: If the directory or any required file is
                missing. The error message names the missing artifact
                and points the caller to the download script.
        """
        if not DINOV2_DIR.is_dir():
            raise FileNotFoundError(
                f"DINOv2 weights directory not found at {DINOV2_DIR}. "
                "Run `python scripts/download_assets.py` once with "
                "network access to populate it."
            )
        if not (DINOV2_DIR / "config.json").is_file():
            raise FileNotFoundError(
                f"Missing config.json in {DINOV2_DIR}. Re-run "
                "`python scripts/download_assets.py`."
            )
        has_safetensors = (DINOV2_DIR / "model.safetensors").is_file()
        has_bin = (DINOV2_DIR / "pytorch_model.bin").is_file()
        if not (has_safetensors or has_bin):
            raise FileNotFoundError(
                f"No model weights found in {DINOV2_DIR}. "
                "Expected `model.safetensors` or `pytorch_model.bin`. "
                "Re-run `python scripts/download_assets.py`."
            )
        return AutoModel.from_pretrained(
            str(DINOV2_DIR),
            local_files_only=True,
        )

    @staticmethod
    def _assert_target_modules_present(
        model: nn.Module, target_modules: List[str]
    ) -> None:
        """Verify each LoRA target module exists in ``model``.

        peft matches target modules by suffix on dotted module names.
        We replicate that contract here so a misconfiguration is caught
        with a precise error instead of silently producing a no-op.

        Raises:
            RuntimeError: If any target name has no matching submodule.
        """
        present = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules()}
        missing = [t for t in target_modules if t not in present]
        if missing:
            # Filter the error sample to descriptive (non-numeric)
            # names; ModuleList indices ("0", "1", ...) leak through
            # the leaf-name view and are useless for diagnosis.
            descriptive = sorted(
                n for n in present if n and not n.isdigit()
            )
            raise RuntimeError(
                f"LoRA target modules {missing} not found in DINOv2. "
                f"Available descriptive leaf module names include: "
                f"{descriptive[:20]}. "
                "Update LORA_TARGET_MODULES in config.py."
            )

    @staticmethod
    def _count_target_sites(
        model: nn.Module, target_modules: List[str]
    ) -> int:
        """Count modules in ``model`` whose leaf name matches a target.

        Mirrors peft's leaf-suffix matching contract. Used to record
        the EXPECTED number of LoRA injection sites before wrapping,
        so post-wrap validation can detect partial injection (some
        attention blocks wrapped, others silently skipped).

        Args:
            model: The pre-wrap backbone.
            target_modules: List of leaf module names that LoRA should
                wrap (e.g. ``["qkv"]``).

        Returns:
            int: Number of submodules whose leaf name appears in
            ``target_modules``.
        """
        targets = set(target_modules)
        return sum(
            1
            for name, _ in model.named_modules()
            if name and name.rsplit(".", 1)[-1] in targets
        )

    @staticmethod
    def _freeze_non_lora_params(model: nn.Module) -> None:
        """Freeze every parameter whose name does not contain ``lora_``."""
        for name, param in model.named_parameters():
            if "lora_" not in name:
                param.requires_grad = False

    @staticmethod
    def _assert_lora_active(
        model: nn.Module, expected_sites: int
    ) -> None:
        """Verify LoRA wrapping produced the expected number of adapters.

        Counts unique LoRA injection sites in the wrapped model by
        deduplicating the prefix that precedes ``.lora_A`` in the
        state-dict keys. This is stronger than a simple
        ``any("lora_" in name)`` check because it catches three failure
        modes that would otherwise pass silently:

        * The classification head (added later) is trainable, masking
          a complete LoRA failure.
        * LoRA was applied incorrectly but unrelated params remain
          trainable.
        * Partial injection -- only some target sites were wrapped
          while others were silently skipped.

        Args:
            model: The peft-wrapped backbone.
            expected_sites: Number of LoRA injection sites the backbone
                should contain, as computed by
                :meth:`_count_target_sites` BEFORE wrapping.

        Raises:
            RuntimeError: If zero LoRA sites were created, if the
                count differs from ``expected_sites``, or if no LoRA
                parameter is trainable.
        """
        # Each wrapped site contributes parameters with the structure
        # ``<module path>.lora_A.<adapter>.weight`` and
        # ``<module path>.lora_B.<adapter>.weight``. Dedupe by the
        # path that precedes ``.lora_A`` to count distinct sites.
        lora_sites = {
            name.split(".lora_A", 1)[0]
            for name in model.state_dict()
            if ".lora_A" in name
        }
        actual_sites = len(lora_sites)

        if actual_sites == 0:
            raise RuntimeError(
                "LoRA wrapping produced zero adapter modules. The peft "
                "call appears to have silently no-op'd. Check that "
                "target_modules names match the backbone's leaf names."
            )
        if actual_sites != expected_sites:
            raise RuntimeError(
                f"LoRA partial injection detected: expected "
                f"{expected_sites} adapter sites (one per target "
                f"submodule in the pre-wrap backbone), but found "
                f"{actual_sites} after wrapping. peft skipped "
                f"{expected_sites - actual_sites} site(s) silently."
            )

        # Final guard: at least one LoRA parameter must be trainable.
        # If freezing accidentally caught LoRA params too, training
        # would no-op despite the wrap succeeding.
        trainable_lora = any(
            "lora_" in name and p.requires_grad
            for name, p in model.named_parameters()
        )
        if not trainable_lora:
            raise RuntimeError(
                "LoRA adapters were attached but none are trainable. "
                "Freezing logic is incorrectly catching LoRA params."
            )
