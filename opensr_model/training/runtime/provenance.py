"""Model-independent run provenance, with a thin Lightning integration."""

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path

import pytorch_lightning as pl
import torch
from omegaconf import OmegaConf


def _now():
    return datetime.now(UTC).isoformat()


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(root, *args):
    try:
        return subprocess.check_output(
            ["git", *args], cwd=root, text=True, stderr=subprocess.DEVNULL,
            timeout=10,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def dataset_manifest(dataset):
    """Record actual DOP20 pair membership; metadata is not a content hash."""
    base = getattr(dataset, "dataset", dataset)
    result = {"count": len(dataset), "type": type(base).__name__}
    if hasattr(base, "dataset_0") and hasattr(base, "dataset_1"):
        result["files"] = {}
        for role, source in (("lr", base.dataset_0), ("hr", base.dataset_1)):
            entries = []
            for value in source.image_paths:
                path = Path(value).resolve()
                stat = path.stat()
                entries.append({"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns})
            result["files"][role] = entries
        result["identity_method"] = "path, size, mtime_ns (not content-hashed)"
    return result


def record_provenance(config, run_dir, *, operation="fit", datasets=None):
    """Snapshot inputs once per invocation; preserve previous runs and resumes."""
    root = Path(__file__).resolve().parents[3]
    plain = OmegaConf.to_container(config, resolve=True) if OmegaConf.is_config(config) else config
    sources = {}
    for folder in ("opensr_model", "scripts", "benchmark"):
        for path in sorted((root / folder).rglob("*")):
            if path.is_file() and path.suffix in {".py", ".yaml", ".toml"}:
                sources[str(path.relative_to(root))] = _hash(path)
    versions = {}
    for name in ("torch", "pytorch-lightning", "lightning", "numpy", "torchvision", "omegaconf", "rasterio"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    checkpoints = {}
    refs = dict(plain.get("model", {}))
    refs["resume_checkpoint"] = plain.get("resume_checkpoint")
    for key in ("pretrained_checkpoint", "autoencoder_checkpoint", "resume_checkpoint"):
        if refs.get(key):
            path = Path(refs[key]).expanduser().resolve()
            checkpoints[key] = {"path": str(path), "sha256": _hash(path)}
    payload = {
        "schema_version": 1, "id": uuid.uuid4().hex,
        "started_at": _now(), "operation": operation, "status": "running",
        "config": plain, "cwd": str(Path.cwd()),
        "git": {"revision": _git(root, "rev-parse", "HEAD"), "status": _git(root, "status", "--porcelain")},
        "source_sha256": sources, "initial_checkpoints": checkpoints,
        "python": platform.python_version(), "platform": platform.platform(),
        "dependencies": versions, "cuda_version": torch.version.cuda,
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "datasets": datasets or {},
    }
    destination = Path(run_dir)
    history = destination / "provenance" / (payload["id"] + ".json")
    _write(history, payload)
    _write(destination / "provenance.json", payload)
    return history, payload


class ProvenanceCallback(pl.Callback):
    def __init__(self, config, run_dir, *, operation="fit"):
        self.config, self.run_dir, self.operation = config, Path(run_dir), operation
        self.record = None

    def _start(self, trainer):
        if not trainer.is_global_zero or self.record is not None:
            return
        dm = trainer.datamodule
        datasets = {
            name: dataset_manifest(getattr(dm, name))
            for name in ("train_dataset", "val_dataset")
            if getattr(dm, name, None) is not None
        }
        self.record = record_provenance(self.config, self.run_dir, operation=self.operation, datasets=datasets)

    def _finish(self, trainer, status, exception=None):
        if not trainer.is_global_zero or self.record is None:
            return
        path, payload = self.record
        payload.update(status=status, finished_at=_now(), global_step=trainer.global_step)
        if exception is not None:
            payload["error"] = {"type": type(exception).__name__, "message": str(exception)}
        _write(path, payload)
        _write(self.run_dir / "provenance.json", payload)

    def on_fit_start(self, trainer, pl_module):
        self._start(trainer)

    def on_fit_end(self, trainer, pl_module):
        self._finish(trainer, "completed")

    def on_validation_start(self, trainer, pl_module):
        if self.operation == "validate":
            self._start(trainer)

    def on_validation_end(self, trainer, pl_module):
        if self.operation == "validate":
            self._finish(trainer, "completed")

    def on_exception(self, trainer, pl_module, exception):
        self._finish(trainer, "failed", exception)
