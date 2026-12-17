import argparse
import logging
from pathlib import Path
from shutil import copy2
from typing import Any

import torch
from omegaconf import OmegaConf

from .data.datasets import get_sr_dataloaders
from .utils import get_device, init_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Super-Resolution Model using Flow Matching")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the YAML configuration file."
    )
    
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose logging output.'
    )
    
    return parser.parse_args()


def main():
    
    args = parse_args()
    config_path = Path(args.config)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found at {args.config}")
    
    config = OmegaConf.load(config_path)
    
    torch.backends.cudnn.deterministic = config.get('job', {}).get('cudnn_deterministic', False)
    
    # configure paths
    job_name = config.get('job', {}).get('name', None)
    if job_name is None:
        raise ValueError("Job name must be specified in the config under 'job.name'")
    
    log_path = Path(config.get('job', {}).get('log_dir', './logs'))
    log_path = log_path / job_name
    log_path.mkdir(parents=True, exist_ok=True)
    
    # copy config file to log directory for reference
    copy2(config_path, log_path / 'config.yaml')
    
    out_path = Path(config.get('job', {}).get('out_dir', './runs'))
    out_path = out_path / job_name
    out_path.mkdir(parents=True, exist_ok=True)
    
    config['paths'] = {
        'log_path': log_path,
        'out_path': out_path
    }
    logger = init_logging(config, verbose=args.verbose)
    logger.info(f'Device: {get_device()}')
    
    job_type = config.get("job", {}).get("type", None)
    if job_type is None:
        raise ValueError("Job type must be specified in the config under 'job.type'")
    
    elif job_type == 'sr_train':
        train_sr_model(config, logger)
        
    elif job_type == 'sr_eval':
        eval_sr_model(config, logger)
    
    elif job_type == 'sr_inference':
        sr_model_inference(config, logger)
    
    elif job_type == 'sr_sliding_window':
        sr_sliding_window_inference(config, logger)
        
    else:
        raise ValueError(
            f"Unknown job type: {job_type}. Must be one of 'sr_train', 'sr_eval', " + \
            "'sr_inference', 'sr_sliding_window'."
        )
    
    if config.get('job', {}).get('add_completed_file', True):
        completed_file_path = out_path / 'COMPLETE'
        completed_file_path.touch()
        logger.info(f"Created completed file at {completed_file_path}")


def train_sr_model(config: dict[str, Any], logger: logging.Logger, tb_logger=None):
    
    from .engine.eval import sr_model_evaluation
    from .models import get_sr_model
    from .utils import get_device
    
    model = get_sr_model(config)
    pretrained_weights = config.get('sr_model', {}).get('pretrained_weights', None)
    if pretrained_weights is not None:
        logger.info(f"Loading pretrained weights from {pretrained_weights}...")
        model.load_state_dict(torch.load(pretrained_weights, map_location=get_device(), weights_only=True))
        logger.info("Pretrained weights loaded successfully.")
    
    if 'discriminator_model' in config:
        from .engine.training import RealESRGANTrainer
        trainer_class = RealESRGANTrainer
    else:
        sampler = config.get('sampling', {}).get('solver', 'euler').lower()
        if sampler == 'ddpm':
            from .engine.training import DDPMSRTrainer
            trainer_class = DDPMSRTrainer
        elif sampler == 'regression':
            from .engine.training import RegressionSRTrainer
            trainer_class = RegressionSRTrainer
        else: # default to flow matching
            from .engine.training import FlowMatchingSRTrainer
            trainer_class = FlowMatchingSRTrainer

    load_checkpoint = config.get('job', {}).get('load_checkpoint', False)
    if load_checkpoint:
        logger.info("`load_checkpoint` is True; loading trainer from checkpoint...")
        trainer = trainer_class.from_checkpoint(config, model)
    else:
        logger.info("`load_checkpoint` is False; initializing new trainer...")
        trainer = trainer_class(config, model)
    
    logger.info("Setting up data loaders...")
    train_loader, val_loader = get_sr_dataloaders(config)
    
    logger.info("Starting super-resolution model training...")
    trainer.tb_logger = tb_logger
    trainer.fit(train_loader, val_loader)
    logger.info("Super-resolution model training complete.")
    
    if config.get("eval", {}).get("enabled", True):
        scores = sr_model_evaluation(config, model)
        if tb_logger is not None and scores:
            tb_logger.log_metrics({f"test/{k.lower()}": v for k, v in scores.items()},
                                  step=trainer.current_epoch)


@torch.no_grad()
def eval_sr_model(config: dict[str, Any], logger: logging.Logger):
    from .engine.eval import sr_model_evaluation
    from .models import get_sr_model
    from .utils import get_device
    
    model = get_sr_model(config)
    logger.info("Loading pretrained weights for evaluation...")
    weights_path = config.get('sr_model', {}).get('pretrained_weights', None)
    
    if weights_path is None:
        raise ValueError("Pretrained weights path must be specified in the config under 'sr_model.pretrained_weights' when running evaluation jobs.")
    
    weights = torch.load(weights_path, map_location=get_device(), weights_only=True)
    model.load_state_dict(weights, strict=False)
    logger.info("Pretrained weights loaded successfully.")

    sr_model_evaluation(config, model)
    

def sr_model_inference(config: dict[str, Any], logger: logging.Logger):
    from .engine.inference import simple_sr_model_inference
    from .models import get_sr_model
    from .utils import get_device
    
    model = get_sr_model(config)
    logger.info("Loading pretrained weights for inference...")
    weights_path = config.get('sr_model', {}).get('pretrained_weights', None)
    
    if weights_path is None:
        raise ValueError("Pretrained weights path must be specified in the config under 'sr_model.pretrained_weights' when running inference jobs.")
    
    weights = torch.load(weights_path, map_location=get_device(), weights_only=True)
    model.load_state_dict(weights, strict=False)
    logger.info("Pretrained weights loaded successfully.")

    simple_sr_model_inference(config, model)


@torch.no_grad()
def sr_sliding_window_inference(config: dict[str, Any], logger: logging.Logger):
    """Run sliding window super-resolution inference on a Sentinel-2 tile."""
    from .engine.sliding_window import SRSlidingWindowProcessor
    from .models import get_sr_model
    from .utils import get_device
    
    # Load SR model
    model = get_sr_model(config)
    logger.info("Loading SR pretrained weights for sliding window inference...")
    weights_path = config.get('sr_model', {}).get('pretrained_weights', None)
    
    if weights_path is None:
        raise ValueError(
            "SR pretrained weights path must be specified in the config under "
            "'sr_model.pretrained_weights' when running sliding window inference."
        )
    
    weights = torch.load(weights_path, map_location=get_device(), weights_only=True)
    model.load_state_dict(weights, strict=False)
    logger.info("SR pretrained weights loaded successfully.")
    
    # Get paths from config
    input_path = Path(config.get('data', {}).get('input_path'))
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    
    output_path = config.get('data', {}).get('output_path', None)
    if output_path is None:
        output_dir = config['paths']['out_path']
        output_path = output_dir / f"{input_path.stem}_sr.tif"
    else:
        output_path = Path(output_path)
    
    if output_path.exists():
        raise FileExistsError(f"Output file already exists: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Initialize processor
    logger.info("Initializing SR sliding window processor...")
    processor = SRSlidingWindowProcessor(config, model)
    
    # Process file
    logger.info(f"Processing input file: {input_path}")
    logger.info(f"Output will be saved to: {output_path}")
    processor.process_file(input_path=input_path, output_path=output_path)
    
    logger.info("Sliding window SR inference complete.")


if __name__ == "__main__":
    main()
