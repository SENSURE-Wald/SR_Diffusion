from logging import getLogger
from typing import Any

from torch.utils.data import DataLoader, Dataset

from opensr_model.data.DOP20Dataset import create_dop_dataset_splits

logger = getLogger(__name__)


def create_dataloaders(config: dict[str, Any], train_dataset: Dataset, val_dataset: Dataset) -> tuple[DataLoader, DataLoader]:
    train_dataloader = DataLoader(
        dataset=train_dataset,
        batch_size=config.batch_size,
        shuffle=config.shuffle,
        pin_memory=config.pin_memory,
        num_workers=config.num_workers,
    )
    
    val_dataloader = DataLoader(
        dataset=val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        pin_memory=config.pin_memory,
        num_workers=config.num_workers,
    )
    
    return train_dataloader, val_dataloader


def get_sr_dataloaders(config: dict[str, Any]) -> tuple[DataLoader, DataLoader]:
    
    logger.info("Setting up super-resolution data loaders...")

    train_dataset, val_dataset = create_dop_dataset_splits(config.dataset_config)
    
    logger.info(f"Training dataset size: {len(train_dataset)} samples.")
    logger.info(f"Validation dataset size: {len(val_dataset)} samples.")
    
    return create_dataloaders(config, train_dataset, val_dataset)