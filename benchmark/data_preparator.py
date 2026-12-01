from torch.utils.data import DataLoader

from opensr_model.data.DOP20Dataset import create_dop_dataset_splits


class DataPreparator:
    def __init__(self, config_loader):
        self.config_loader = config_loader

    def prepare_data(self):
        dataset = create_dop_dataset_splits(self.config_loader.dataset_config)

        if dataset.count== 0:
            raise ValueError(
                "No evaluation samples found in dataset config. "
            )

        return DataLoader(
            dataset=dataset,
            batch_size=self.config_loader.testing_config.batch_size,
            shuffle=False,
            pin_memory=self.config_loader.testing_config.pin_memory,
            num_workers=self.config_loader.testing_config.num_workers,
        )
