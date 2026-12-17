from logging import getLogger
from typing import Any

from torch.utils.data import DataLoader, Dataset

from opensr_model.data.DOP20Dataset import create_dop_dataset_splits, create_split
from .transforms import get_transforms

logger = getLogger(__name__)


class AugmentedPairs(Dataset):
    """Apply one random spatial transform to both resolutions of each pair."""

    def __init__(self, dataset, transform):
        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return self.transform(*self.dataset[index])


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
    
    if not len(train_dataset) or not len(val_dataset):
        raise ValueError("Expected non-empty DOP20 train and val splits under dataset_config paths")
    transform = get_transforms(config)
    if transform is not None:
        train_dataset = AugmentedPairs(train_dataset, transform)

    logger.info(f"Training dataset size: {len(train_dataset)} samples.")
    logger.info(f"Validation dataset size: {len(val_dataset)} samples.")
    
    return create_dataloaders(config, train_dataset, val_dataset)


def get_test_dataloader(config) -> DataLoader:
    data = config.dataset_config
    test = create_split(data.lr_dataset, data.hr_dataset, "test")
    return DataLoader(
        test, batch_size=config.training_config.get("val_batch_size", 1),
        num_workers=config.training_config.num_workers,
        pin_memory=config.training_config.pin_memory, shuffle=False,
    )
