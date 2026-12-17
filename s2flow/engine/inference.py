from logging import getLogger
from pathlib import Path
from typing import Any

import rasterio as rio
import torch
from torch import nn
from tqdm import trange

from ..data.transforms import prepare_condition, select_s2_bands
from ..data.utils import scale
from ..engine.sampling import get_sampler
from ..utils import get_device

logger = getLogger(__name__)


@torch.no_grad()
def simple_sr_model_inference(config: dict[str, Any], model: nn.Module) -> None:
    """ Simple inference routine for super-resolution using the provided model.
    
    DOP20 jobs read the original Sentinel-2 bands and export float SR images.
    Legacy jobs expect images resampled to the target grid.

    Args:
        config (Dict[str, Any]): Configuration dictionary.
        model (nn.Module): Super-resolution model to use for inference.
    """
    
    model.eval()
    data_root_path = Path(config.get('data', {}).get('data_root_path', './data'))
    glob_pattern = config.get('data', {}).get('glob_pattern', '*.tif')
    out_root_path = Path(config.get('data', {}).get('out_root_path', './out'))
    out_root_path.mkdir(parents=True, exist_ok=True)
    
    input_files = sorted(data_root_path.glob(glob_pattern))
    logger.info(f"Found {len(input_files)} input files for inference.")
    
    device = get_device()
    sampler = get_sampler(config, model)
    data = config.get("dataset_config")
    batch_size = config.get("training_config", {}).get("val_batch_size", 1)
    
    logger.info(f"Starting SR inference with batch size {batch_size} for {len(input_files)} files...")
    with trange(0, len(input_files), batch_size, desc="SR Inference") as pbar:
        for start_idx in pbar:
            end_idx = min(start_idx + batch_size, len(input_files))
            batch_files = input_files[start_idx:end_idx]
            
            input_tensors = []
            profiles = []
            filepaths = []
            
            for input_path in batch_files:
                # Use context manager and read file once
                with rio.open(input_path) as src:
                    input_image = src.read()  # [C, H, W]
                    profile = src.profile.copy()
                
                image = torch.from_numpy(input_image).float()
                if data:
                    input_tensor = select_s2_bands(image, data.lr_dataset)
                    height, width = data.hr_dataset.image_size
                    transform = profile["transform"] * rio.Affine.scale(
                        image.shape[-1] / width, image.shape[-2] / height
                    )
                    profile.update(height=height, width=width, transform=transform,
                                   dtype="float32", count=config.sr_model.out_channels, nodata=None)
                else:
                    input_tensor = scale(image, in_range=(0, 10000), out_range=(-1, 1))
                
                input_tensors.append(input_tensor)
                profiles.append(profile)
                filepaths.append(input_path.relative_to(data_root_path))
            
            input_batch = torch.stack(input_tensors).to(device)
            
            if data:
                input_batch = prepare_condition(input_batch, data.hr_dataset.image_size)
            prediction = sampler.sample(input_batch).float().cpu()
            if data:
                output_batch = ((prediction.clamp(-1, 1) + 1) / 2).numpy()
            else:
                output_batch = scale(prediction, in_range=(-1, 1), out_range=(0, 10000)).numpy()
            
            for i in range(output_batch.shape[0]):
                out_image = output_batch[i]
                out_profile = profiles[i].copy()
                out_path = out_root_path / filepaths[i]
                out_path.parent.mkdir(parents=True, exist_ok=True)
                
                with rio.open(out_path, 'w', **out_profile) as dst:
                    dst.write(out_image)
    
    logger.info(f"SR inference completed. Outputs saved to {out_root_path}.")
