from scripts.train_denoiser import run_training


class ModelTrainer:
    def __init__(self, model, config_loader, data_loader):
        self.model = model
        self.config_loader = config_loader
        self.data_loader = data_loader

class OpenSRModelTrainer(ModelTrainer):
    def __init__(self, model, config_loader, data_loader):
        super().__init__(model, config_loader, data_loader)

    def train(self):
        run_training(
            config=self.config_loader.yaml,
            validate_only=False,
        )

# Training is shared with scripts/train_denoiser.py.
class Swin2SRModelTrainer(ModelTrainer):
    def __init__(self, model, config_loader, data_loader):
        super().__init__(model, config_loader, data_loader)

    def train(self):
        pass
