from opensr_model.training.cli import run_training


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
            prepare_only=False,
            seed_everything=False
        )   

# look opensr_model/training/cli.py run_training()
class Swin2SRModelTrainer(ModelTrainer):
    def __init__(self, model, config_loader, data_loader):
        super().__init__(model, config_loader, data_loader)

    def train(self):
        pass