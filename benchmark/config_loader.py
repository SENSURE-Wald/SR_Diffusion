from omegaconf import OmegaConf

from opensr_model.training.runtime.config import load_training_config


class ConfigLoader:
    def __init__(self, config_path):
        self.config_path = config_path
        self.yaml = None

    def load(self):
        self.yaml = OmegaConf.load(self.config_path)

class OpenSRTrainingConfigLoader(ConfigLoader):
    def __init__(self, config_path):
        super().__init__(config_path)

    def load(self):
        self.yaml = load_training_config(
            self.config_path,
        )