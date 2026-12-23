import argparse
import pathlib
from typing import Any

import friendlywords
import lightning as L
import torch
import torchvision
from lightning.pytorch import loggers as pl_loggers
from omegaconf import DictConfig, ListConfig, OmegaConf
from omegaconf.base import ContainerMetadata
from omegaconf.nodes import AnyNode
from torch.utils.data import DataLoader

from opensr_model.autoencoder.autoencoder import AutoencoderKLLightning
from opensr_model.data.DOP20Dataset import MultiSpectralDataset

torch.serialization.add_safe_globals([DictConfig, ListConfig, AnyNode, ContainerMetadata, Any, dict])

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("-l", "--load", type=pathlib.Path)
    parser.add_argument("-c", "--config", type=pathlib.Path, default="opensr_model/configs/config_autoencoder_dop20.yaml")
    args = parser.parse_args()
    log_name = pathlib.Path(str(args.config.name).split(".")[0] + "_" + friendlywords.generate(2, separator="-"))

    config = OmegaConf.load(args.config)
    ddconfig = config.first_stage_config
    embed_dim = 4
    training_config = config.training_config
    device = training_config.device
    seed = training_config.seed

    L.seed_everything(seed)

    reconstruction_loss = torch.nn.L1Loss()
    model = AutoencoderKLLightning(
        ddconfig, embed_dim, loss=reconstruction_loss, learning_rate=training_config.learning_rate
    )

    def create_dop_split(config, split):
        config_ = config.copy()

        config_.data_path = pathlib.Path(config.data_path) / split / "dop"

        return MultiSpectralDataset(**config_)

    val_dataset = create_dop_split(config.dataset_config.hr_dataset, "val")
    train_dataset = create_dop_split(config.dataset_config.hr_dataset, "train")

    train_dataloader = DataLoader(
        dataset=train_dataset,
        batch_size=training_config.batch_size,
        shuffle=training_config.shuffle,
        pin_memory=training_config.pin_memory,
        num_workers=training_config.num_workers,
    )

    val_dataloader = DataLoader(
        dataset=val_dataset,
        batch_size=training_config.batch_size,
        shuffle=False,
        pin_memory=training_config.pin_memory,
        num_workers=training_config.num_workers,
    )
    print(f"Logging data to: {log_name}")
    logger = pl_loggers.TensorBoardLogger(save_dir="logs/", name=log_name, version="")
    trainer = L.Trainer(
        logger=logger,
        accelerator="gpu",
        devices=device,
        max_epochs=training_config.epochs,
        strategy="ddp_find_unused_parameters_true",
    )

    trainer.fit(
        model,
        train_dataloaders=train_dataloader,
        val_dataloaders=val_dataloader,
        ckpt_path=args.load,
        weights_only=False,
    )

    image = train_dataset[0]
    model.eval()
    with torch.no_grad():
        output, _ = model(image.unsqueeze(0).to(model.device))
    output = output.clamp(0, 1).detach().cpu()
    print(output[0].shape, image.shape)
    image = torchvision.transforms.ToPILImage()(output[0, :3])
    image.save("foo.png")
    if output.shape[1] == 4:
        torchvision.transforms.ToPILImage()(output[0, 3:4]).save("foo_nir.png")
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=training_config.learning_rate)

    for lr, hr in tqdm(dataloader):
        hr = hr.to(device)
        output, posterior = model(hr)
        rec_loss = reconstruction_loss(output, hr)
        kl_loss = posterior.kl().mean()
        loss = rec_loss + kl_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        print(loss.item()
    """
