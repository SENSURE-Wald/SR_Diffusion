"""Train the OpenSR denoiser on the existing DOP20 train/val directories.

Run from SR_Diffusion: python -m scripts.train_denoiser -c CONFIG.yaml
Paths in the configuration are relative to the working directory, as in
train_autoencoder.py. --load resumes a full Lightning training checkpoint;
--autoencoder and --pretrained initialize weights for a new training run.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pytorch_lightning as pl
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from opensr_model.data.DOP20Dataset import create_dop_dataset_splits
from opensr_model.training.data.paired import LoaderDataModule, OpenSRPairAdapter
from opensr_model.training.runtime.builders import (
    build_callbacks,
    build_logger,
    build_module,
    validate_resume_checkpoint,
)
from opensr_model.training.runtime.config import (
    as_plain_dict,
    load_model_config,
    load_training_config,
    save_resolved_config,
)
from opensr_model.training.runtime.provenance import ProvenanceCallback


def build_datamodule(config: DictConfig, model_config: DictConfig) -> LoaderDataModule:
    """Keep file loading/splitting in DOP20Dataset and adapt only its output."""
    training_config = config.training_config
    train_dataset, val_dataset, _test_dataset = create_dop_dataset_splits(
        config.dataset_config
    )
    adapter_options = {
        "channels": int(model_config.first_stage_config.in_channels),
        "hr_key": str(model_config.other.get("first_stage_key", "image")),
        "lr_key": str(model_config.other.get("cond_stage_key", "LR_image")),
    }
    train_dataset = OpenSRPairAdapter(train_dataset, **adapter_options)
    val_dataset = OpenSRPairAdapter(val_dataset, **adapter_options)
    if not len(train_dataset) or not len(val_dataset):
        raise ValueError("Training and validation splits must both contain paired images")
    train_dataloader = DataLoader(
        dataset=train_dataset,
        batch_size=training_config.batch_size,
        shuffle=training_config.shuffle,
        pin_memory=training_config.pin_memory,
        num_workers=training_config.num_workers,
    )
    val_dataloader = DataLoader(
        dataset=val_dataset,
        batch_size=training_config.get("val_batch_size", 1),
        shuffle=False,
        pin_memory=training_config.pin_memory,
        num_workers=training_config.num_workers,
    )
    datamodule = LoaderDataModule(train_dataloader, val_dataloader)
    # Fail before allocating the model if the first real pairs violate its contract.
    train_dataset[0]
    val_dataset[0]
    return datamodule


def run_training(config: DictConfig, *, validate_only: bool = False) -> None:
    """Build the denoiser, wrap our loaders and hand both to Lightning."""
    config = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
    training_config = config.training_config
    seed = int(training_config.get("seed", 42))
    pl.seed_everything(seed, workers=True)
    torch.set_float32_matmul_precision(str(config.get("float32_matmul_precision", "high")))
    run_dir = Path(str(config.get("run_dir", "logs/denoiser"))).expanduser().resolve()
    resume = config.get("resume_checkpoint")
    if resume:
        validate_resume_checkpoint(resume)
    model_config = load_model_config(config.model.architecture_config)
    datamodule = build_datamodule(config, model_config)

    # Shared module, checkpoint and logger construction.
    runtime = OmegaConf.merge(
        {
            "seed": seed,
            "training": {"optimizer": {"learning_rate": training_config.learning_rate}},
            "trainer": {
                "accelerator": training_config.get("accelerator", "auto"),
                "devices": training_config.get("device", "auto"),
                "max_epochs": training_config.get("epochs", 1),
            },
            "checkpoint": {"monitor": "val/loss", "mode": "min"},
            "logging": {"type": "csv", "images": {"nir_band": None}},
        },
        {key: config[key] for key in ("model", "training", "trainer", "checkpoint", "logging") if key in config},
    )
    validation = runtime.training.get("validation", {})
    if "sen2neon" in validation or "raw_s2" in validation:
        raise ValueError("External transfer validation is no longer supported; validation uses dataset_config val splits")
    module = build_module(model_config, runtime, resuming=bool(resume))
    logger = build_logger(runtime.logging, run_dir)
    callbacks = build_callbacks(runtime, run_dir, logger is not False)
    record = OmegaConf.merge(config, runtime, {"run_dir": str(run_dir)})
    record.model.architecture_config = model_config
    callbacks.append(ProvenanceCallback(record, run_dir, operation="validate" if validate_only else "fit"))
    trainer = pl.Trainer(
        **as_plain_dict(runtime.trainer),
        default_root_dir=str(run_dir),
        logger=logger,
        callbacks=callbacks,
    )
    if trainer.is_global_zero:
        save_resolved_config(record, run_dir / "resolved_config.yaml")
    if validate_only:
        trainer.validate(module, datamodule=datamodule, ckpt_path=resume)
    else:
        trainer.fit(module, datamodule=datamodule, ckpt_path=resume)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--config", type=Path, default=Path(__file__).resolve().parents[1] / "opensr_model/configs/config_denoiser.yaml")
    parser.add_argument("-l", "--load", "--resume", dest="resume", type=Path)
    parser.add_argument("--pretrained", type=Path)
    parser.add_argument("--autoencoder", type=Path)
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(argv)
    config = load_training_config(args.config, overrides=args.overrides)
    for field, value in (("resume_checkpoint", args.resume), ("model.pretrained_checkpoint", args.pretrained), ("model.autoencoder_checkpoint", args.autoencoder)):
        if value is not None:
            OmegaConf.update(config, field, str(value.expanduser().resolve()))
    run_training(config, validate_only=args.validate_only)


if __name__ == "__main__":
    main()
