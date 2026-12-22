from torch.utils.data import DataLoader

from opensr_model.data.DOP20Dataset import create_split


def prepare_data(config):
    test = create_split(config.dataset_config.lr_dataset, config.dataset_config.hr_dataset, "test")
    
    if len(test) == 0:
        raise ValueError(
            "No evaluation samples found in dataset config. "
        )

    return DataLoader(
        dataset=test,
        batch_size=config.testing_config.batch_size,
        shuffle=False,
        pin_memory=config.testing_config.pin_memory,
        num_workers=config.testing_config.num_workers,
    )