"""Model, logger and checkpoint construction for denoiser training."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytorch_lightning as pl
from omegaconf import DictConfig
from pytorch_lightning.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from pytorch_lightning.loggers import CSVLogger

from ..modules.diffusion import DiffusionTrainingModule
from .callbacks import (
    NativeCheckpointCallback,
    NvidiaPowerCostLogger,
    ReconstructionImageLogger,
)
from .checkpoints import load_checkpoint_payload
from .config import as_plain_dict


def build_module(
    model_config: DictConfig,
    config: DictConfig,
    *,
    resuming: bool = False,
) -> pl.LightningModule:
    pretrained = config.model.get("pretrained_checkpoint")
    autoencoder_checkpoint = config.model.get("autoencoder_checkpoint")
    allow_random = bool(config.model.get("allow_random_first_stage", False))
    if (
        not resuming
        and not pretrained
        and not autoencoder_checkpoint
        and not allow_random
    ):
        raise ValueError(
            "Diffusion training requires model.pretrained_checkpoint (full model) or "
            "model.autoencoder_checkpoint (stage-1 output). Set "
            "model.allow_random_first_stage=true only for architecture smoke tests."
        )
    optimizer = as_plain_dict(config.training.get("optimizer", {}))
    scheduler = as_plain_dict(config.training.get("scheduler", {}))
    sharpness = as_plain_dict(config.training.get("sharpness", {}))
    validation = as_plain_dict(config.training.get("validation", {}))
    scheduler_name = str(scheduler.get("name", "plateau")).lower()
    patience: int | None
    if scheduler_name in {"constant", "none", "null"}:
        patience = None
    elif scheduler_name == "plateau":
        patience = int(scheduler.get("patience", 10))
    else:
        raise ValueError(
            "Diffusion scheduler must be 'constant' or 'plateau'; "
            f"got {scheduler_name!r}"
        )
    return DiffusionTrainingModule(
        model_config,
        learning_rate=float(optimizer.get("learning_rate", optimizer.get("lr", 1e-4))),
        weight_decay=float(optimizer.get("weight_decay", 0.0)),
        adam_betas=tuple(optimizer.get("betas", (0.9, 0.999))),
        scheduler_factor=float(scheduler.get("factor", 0.5)),
        scheduler_patience=patience,
        scheduler_min_lr=float(scheduler.get("min_lr", 0.0)),
        pretrained_checkpoint=None if resuming else pretrained,
        autoencoder_checkpoint=None if resuming else autoencoder_checkpoint,
        sharpness_config=sharpness,
        validation_num_samples=int(validation.get("num_samples", 4)),
        validation_image_batches=int(validation.get("image_batches", 1)),
        validation_sample_every_n_epochs=int(validation.get("every_n_epochs", 1)),
        validation_sampling_steps=int(validation.get("sampling_steps", 100)),
        validation_sampling_eta=float(validation.get("sampling_eta", 0.95)),
        validation_sampling_temperature=float(validation.get("temperature", 1.0)),
        validation_seed=int(validation.get("seed", config.training_config.get("seed", 42))),
        validation_use_ema=bool(validation.get("use_ema", True)),
        validation_detail_crop_size=int(validation.get("detail_crop_size", 64)),
    )


def build_logger(config: DictConfig, run_dir: Path) -> Any:
    logger_type = str(config.get("type", "csv")).lower()
    if logger_type in {"none", "false", "disabled"}:
        return False
    save_dir = Path(str(config.get("save_dir", run_dir / "logs"))).expanduser()
    if not save_dir.is_absolute():
        save_dir = run_dir / save_dir
    name = str(config.get("name", "opensr"))
    version = config.get("version")
    common: dict[str, Any] = {"save_dir": str(save_dir), "name": name}
    if version is not None:
        common["version"] = str(version)
    if logger_type == "csv":
        return CSVLogger(**common)
    if logger_type == "campaign":
        from .campaign_logging import CampaignLogger

        return CampaignLogger(run_dir)
    if logger_type == "tensorboard":
        try:
            from pytorch_lightning.loggers import TensorBoardLogger

            return TensorBoardLogger(**common)
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "Install opensr-model[train] for TensorBoard logging"
            ) from exc
    if logger_type == "wandb":
        try:
            from pytorch_lightning.loggers import WandbLogger

            return WandbLogger(
                project=str(config.get("project", "opensr-training")),
                name=name,
                save_dir=str(save_dir),
                log_model=bool(config.get("log_model", False)),
                **{
                    key: config[key]
                    for key in ("entity", "group", "id", "resume", "tags", "mode")
                    if config.get(key) is not None
                },
            )
        except ImportError as exc:  # pragma: no cover
            raise ImportError("Install opensr-model[wandb] for W&B logging") from exc
    raise ValueError("logging.type must be csv, tensorboard, wandb, or none")


def build_callbacks(
    config: DictConfig,
    run_dir: Path,
    has_logger: bool,
) -> list[pl.Callback]:
    checkpoint = config.checkpoint
    resume_dir = _under_run_dir(
        run_dir, checkpoint.get("resume_dir", "checkpoints/resume")
    )
    resume_dir.mkdir(parents=True, exist_ok=True)
    callbacks: list[pl.Callback] = []
    if bool(config.trainer.get("enable_checkpointing", True)):
        callbacks.append(
            ModelCheckpoint(
                dirpath=str(resume_dir),
                filename="epoch={epoch:04d}-step={step}",
                monitor=str(checkpoint.get("monitor", "val/loss")),
                mode=str(checkpoint.get("mode", "min")),
                save_top_k=int(checkpoint.get("save_top_k", 1)),
                save_last=bool(checkpoint.get("save_last", True)),
                every_n_epochs=int(checkpoint.get("every_n_epochs", 1)),
                save_weights_only=False,
                auto_insert_metric_name=False,
            )
        )
        rolling = checkpoint.get("rolling", {})
        if bool(rolling.get("enabled", True)):
            rolling_dir = _under_run_dir(
                run_dir, rolling.get("dir", "checkpoints/rolling")
            )
            rolling_dir.mkdir(parents=True, exist_ok=True)
            callbacks.append(
                ModelCheckpoint(
                    dirpath=str(rolling_dir),
                    filename="step={step:08d}",
                    monitor=None,
                    save_top_k=int(rolling.get("save_top_k", 1)),
                    save_last=False,
                    every_n_train_steps=int(rolling.get("every_n_train_steps", 10_000)),
                    save_on_train_epoch_end=False,
                    save_weights_only=False,
                    auto_insert_metric_name=False,
                )
            )
    if has_logger:
        callbacks.append(LoggingRateMonitorSafe(logging_interval="step"))

    cost = config.logging.get("cost", {})
    if (
        has_logger
        and str(config.logging.get("type", "csv")).lower() in {"wandb", "campaign"}
        and bool(cost.get("enabled", True))
    ):
        callbacks.append(
            NvidiaPowerCostLogger(
                electricity_eur_per_kwh=float(
                    cost.get("electricity_eur_per_kwh", 0.30)
                ),
                overhead_watts=float(cost.get("overhead_watts", 200.0)),
                every_n_steps=int(
                    cost.get(
                        "every_n_steps", config.trainer.get("log_every_n_steps", 20)
                    )
                ),
            )
        )

    images = config.logging.get("images", {})
    if bool(images.get("enabled", True)):
        callbacks.append(
            ReconstructionImageLogger(
                max_images=int(images.get("max_images", 4)),
                every_n_epochs=int(images.get("every_n_epochs", 1)),
                output_dir=images.get("output_dir"),
                rgb_bands=tuple(images.get("rgb_bands", (0, 1, 2))),
                nir_band=images.get("nir_band", 3),
                value_min=float(images.get("value_min", 0.0)),
                value_max=float(images.get("value_max", 0.3)),
                stretch_percentiles=tuple(
                    images.get("stretch_percentiles", (2.0, 98.0))
                ),
            )
        )

    native = checkpoint.get("native", {})
    if bool(native.get("enabled", True)):
        native_dir = _under_run_dir(run_dir, native.get("dir", "checkpoints/native"))
        callbacks.append(
            NativeCheckpointCallback(
                dirpath=str(native_dir),
                monitor=str(checkpoint.get("monitor", "val/loss")),
                mode=str(checkpoint.get("mode", "min")),
                save_last=bool(native.get("save_last", True)),
                save_best=bool(native.get("save_best", True)),
                every_n_epochs=int(native.get("every_n_epochs", 1)),
                weight_source=str(native.get("weight_source", "ema")),
            )
        )

    early = checkpoint.get("early_stopping", {})
    if bool(early.get("enabled", False)):
        callbacks.append(
            EarlyStopping(
                monitor=str(checkpoint.get("monitor", "val/loss")),
                mode=str(checkpoint.get("mode", "min")),
                patience=int(early.get("patience", 20)),
                min_delta=float(early.get("min_delta", 0.0)),
            )
        )
    return callbacks


class LoggingRateMonitorSafe(LearningRateMonitor):
    """Named subclass so old resume metadata cannot collide with callbacks."""


def _under_run_dir(run_dir: Path, value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else run_dir / path


def validate_resume_checkpoint(path: str | Path) -> None:
    payload = load_checkpoint_payload(path)
    optimizer_states = payload.get("optimizer_states")
    loops = payload.get("loops")
    if (
        not isinstance(optimizer_states, list)
        or not optimizer_states
        or not all(isinstance(item, Mapping) for item in optimizer_states)
        or not isinstance(loops, Mapping)
    ):
        raise ValueError(
            f"{path} is a native/legacy weights checkpoint, not a complete Lightning "
            "resume checkpoint. Use model.pretrained_checkpoint instead."
        )
