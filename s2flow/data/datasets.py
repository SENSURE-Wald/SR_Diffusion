from logging import getLogger
from typing import Any

from torch.utils.data import DataLoader, Dataset

from opensr_model.data.DOP20Dataset import create_dop_dataset_splits

logger = getLogger(__name__)


def create_dataloaders(config: dict[str, Any], train_dataset: Dataset, val_dataset: Dataset) -> tuple[DataLoader, DataLoader]:
    training_config = config.training_config
    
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
    
    return train_dataloader, val_dataloader


def get_sr_dataloaders(config: dict[str, Any]) -> tuple[DataLoader, DataLoader]:
    
    logger.info("Setting up super-resolution data loaders...")

    train_dataset, val_dataset, _ = create_dop_dataset_splits(config.dataset_config)
    
    logger.info(f"Training dataset size: {len(train_dataset)} samples.")
    logger.info(f"Validation dataset size: {len(val_dataset)} samples.")
    
    return create_dataloaders(config, train_dataset, val_dataset)