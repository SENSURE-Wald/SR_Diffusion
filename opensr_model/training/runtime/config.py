"""Configuration helpers for the paired-data denoiser training entrypoint."""

from importlib.resources import files
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf


def package_config_path(name: str) -> Path:
    return Path(str(files("opensr_model").joinpath("configs", name)))


def load_training_config(path, *, overrides=None) -> DictConfig:
    """Load DOP20 training configuration; paths remain relative to launch cwd."""
    config = OmegaConf.load(Path(path).expanduser())
    if overrides:
        config = OmegaConf.merge(config, OmegaConf.from_dotlist(list(overrides)))
    OmegaConf.resolve(config)
    validate_training_config(config)
    return config


def validate_training_config(config: DictConfig) -> None:
    for key in ("model", "dataset_config", "training_config"):
        if key not in config:
            raise ValueError(f"Training configuration is missing section {key!r}")
    if "architecture_config" not in config.model:
        raise ValueError("model.architecture_config is required")
    if config.dataset_config.get("type") != "paired":
        raise ValueError("dataset_config.type must be paired")
    for key in ("lr_dataset", "hr_dataset"):
        if key not in config.dataset_config:
            raise ValueError(f"dataset_config.{key} is required")


def load_model_config(
    reference: str | Path | DictConfig | dict[str, Any],
) -> DictConfig:
    if OmegaConf.is_config(reference):
        return reference
    if isinstance(reference, dict):
        return OmegaConf.create(reference)

    path = Path(str(reference)).expanduser()
    if not path.is_file() and path.parent == Path("."):
        package_candidate = package_config_path(path.name)
        if package_candidate.is_file():
            path = package_candidate
    if not path.is_file():
        raise FileNotFoundError(
            f"Model architecture configuration not found: {reference}"
        )
    config = OmegaConf.load(path)
    OmegaConf.resolve(config)
    required = ("first_stage_config", "cond_stage_config", "denoiser_settings", "other")
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"Model configuration is missing: {', '.join(missing)}")
    return config


def save_resolved_config(config: DictConfig, destination: str | Path) -> Path:
    destination = Path(destination).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config, destination, resolve=True)
    return destination


def as_plain_dict(config: Any) -> dict[str, Any]:
    if OmegaConf.is_config(config):
        result = OmegaConf.to_container(config, resolve=True)
        if not isinstance(result, dict):
            raise TypeError("Expected a mapping configuration")
        return result
    return dict(config)
