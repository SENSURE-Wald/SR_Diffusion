import argparse
from pathlib import Path

import friendlywords
import lightning as L
import torch
from lightning.pytorch import loggers as pl_loggers
from omegaconf import OmegaConf

from s2flow.cli import train_sr_model
from s2flow.utils import init_logging


def select_run(config, config_stem, resume=None):
    job = config.job

    if resume is not None or job.load_checkpoint:
        name = resume if resume is not None else job.get("run_name", job.name)

        if not name or Path(name).name != name or name == "..":
            raise ValueError("Expected a run directory name under job.out_dir")
        
        checkpoint = Path(job.out_dir) / name / job.checkpoint_filename

        if not checkpoint.is_file():
            raise FileNotFoundError(f"Cannot resume without checkpoint: {checkpoint}")
        
        job.load_checkpoint = True
        return name

    # Reserve the output directory before seeding, including for concurrent runs.
    while True:
        name = f"{config_stem}_{friendlywords.generate(2, separator='-')}"

        if (Path(job.log_dir) / name).exists():
            continue

        try:
            (Path(job.out_dir) / name).mkdir(parents=True)
        except FileExistsError:
            continue

        return name


def run_training(config, config_stem="config_s2flow_srtrain", resume=None):
    log_name = select_run(config, config_stem, resume)
    config.job.run_name = log_name

    L.seed_everything(config.training_config.seed, workers=True)
    torch.backends.cudnn.deterministic = config.job.cudnn_deterministic
    torch.backends.cudnn.benchmark = not config.job.cudnn_deterministic

    tb_logger = pl_loggers.TensorBoardLogger(
        save_dir=config.job.log_dir, name=log_name, version=""
    )

    log_path = Path(tb_logger.log_dir)
    out_path = Path(config.job.out_dir) / log_name
    log_path.mkdir(parents=True, exist_ok=True)

    snapshot = "config_resume.yaml" if config.job.load_checkpoint else "config.yaml"
    
    OmegaConf.save(config, log_path / snapshot, resolve=True)
    config.paths = {
        "log_path": log_path,
        "out_path": out_path,
        "pca_dir": Path(config.job.out_dir) / config.job.name,
    }
    logger = init_logging(config)

    try:
        tb_logger.log_hyperparams(OmegaConf.to_container(config.hyperparameters, resolve=True))
        train_sr_model(config, logger, tb_logger)
    finally:
        tb_logger.experiment.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--config", type=Path, default=Path(__file__).resolve().parents[1] / "s2flow/configs/config_s2flow_srtrain.yaml")
    parser.add_argument("--resume", metavar="RUN_NAME", help="Continue a run under job.out_dir")
    args = parser.parse_args(argv)

    config = OmegaConf.load(args.config)

    run_training(config, args.config.stem, args.resume)

if __name__ == "__main__":
    main()
