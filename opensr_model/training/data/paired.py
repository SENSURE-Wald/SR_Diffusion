"""Adapt existing paired datasets and loaders to OpenSR Lightning training."""

import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, Dataset


class OpenSRPairAdapter(Dataset):
    """Expose (LR, HR) tensors without changing their bands or value range."""

    def __init__(self, dataset, *, channels, hr_key="image", lr_key="LR_image"):
        self.dataset = dataset
        self.channels = channels
        self.hr_key = hr_key
        self.lr_key = lr_key
        if hr_key == lr_key:
            raise ValueError("HR and LR keys must differ")

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        lr, hr = self.dataset[index]
        for name, image in (("LR", lr), ("HR", hr)):
            if not isinstance(image, torch.Tensor) or image.ndim != 3:
                raise ValueError(f"Sample {index}: {name} must be a CxHxW tensor")
            if image.shape[0] != self.channels:
                raise ValueError(
                    f"Sample {index}: {name} has {image.shape[0]} channels; "
                    f"the model requires {self.channels}. Check dataset channel selection."
                )
            if not torch.isfinite(image).all():
                raise ValueError(f"Sample {index}: {name} contains non-finite values")
        if hr.shape[-2:] != (lr.shape[-2] * 4, lr.shape[-1] * 4):
            raise ValueError(f"Sample {index}: OpenSR requires HR dimensions exactly 4x LR")
        return {self.hr_key: hr.float(), self.lr_key: lr.float()}


class LoaderDataModule(pl.LightningDataModule):
    """Give Lightning existing loaders, including datasets for image previews."""

    def __init__(self, train_loader: DataLoader, val_loader: DataLoader):
        super().__init__()
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.train_dataset = train_loader.dataset
        self.val_dataset = val_loader.dataset
        if not len(self.train_dataset) or not len(self.val_dataset):
            raise ValueError("Training and validation datasets must both be nonempty")

    def train_dataloader(self):
        return self.train_loader

    def val_dataloader(self):
        return self.val_loader
