from collections.abc import Callable
from logging import getLogger
from typing import Any

import torch
import torch.nn.functional as functional
import torchvision.transforms.functional as F

logger = getLogger(__name__)


class SpatialDataAugmentations:
    '''
    Simple data augmentation that applies random rotation, horizontal, and vertical flips.
    Applies the same random transforms to all input tensors.
    '''
    @staticmethod
    def __call__(*images: torch.Tensor):
        # Generate random transforms
        do_hflip = torch.rand(1) > 0.5
        do_vflip = torch.rand(1) > 0.5
        rot_angle = torch.randint(0, 4, (1,)).item()

        transformed = []
        for img in images:
            if do_hflip:
                img = F.hflip(img)
            if do_vflip:
                img = F.vflip(img)
            img = torch.rot90(img, rot_angle, dims=[-2, -1])
            transformed.append(img)
        return tuple(transformed)


def get_transforms(config: dict[str, Any]) -> Callable | None:
    logger.debug("Setting up data transforms...")
    augmentations = config.get('training_config', {}).get('augmentations')
    if augmentations == 'spatial':
        logger.info("Using spatial data augmentations.")
        return SpatialDataAugmentations()
    else:
        logger.info("No data augmentations will be applied.")
        return None


def select_s2_bands(image: torch.Tensor, lr_config) -> torch.Tensor:
    """Apply the DOP20 loader's channel order and gain to a raw float TIFF."""
    channels = lr_config.channels
    rgb = [channels[i] for i in lr_config.rgb_channels]
    indices = rgb + [i for i in channels if i not in rgb]
    return (image[indices].float() * lr_config.gain).clamp(0, 1)


def prepare_condition(lr: torch.Tensor, size) -> torch.Tensor:
    """Map a batch of [0, 1] Sentinel-2 images onto the SR grid."""
    size = tuple(size)
    if lr.shape[-2:] != size:
        lr = functional.interpolate(
            lr, size=size, mode="bicubic", align_corners=False, antialias=True
        )
    return lr.clamp(0, 1) * 2 - 1


def prepare_sr_batch(lr: torch.Tensor, hr: torch.Tensor):
    return prepare_condition(lr, hr.shape[-2:]), hr * 2 - 1
