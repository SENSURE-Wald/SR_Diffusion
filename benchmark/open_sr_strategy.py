import torch
from omegaconf import OmegaConf

import opensr_model
from benchmark.model_tester import OpenSRModelTester
from benchmark.strategy import Strategy


class OpenSRStrategy(Strategy):
    def execute(self):
        print ("Executing OpenSR strategy...")

        config = OmegaConf.load(self.config_path)
        
        devices = self.testing_config.get("device", [0])
        device_index = devices[0] if not isinstance(devices, int) else 0
        device = torch.device(f"cuda:{device_index}" if torch.cuda.is_available() else "cpu")

        model = opensr_model.SRLatentDiffusion(config, device=device)  # create model
        model.load_pretrained(config.ckpt_version)  # load checkpoint
        assert model.training == False, "Model has to be in eval mode."

        tester = OpenSRModelTester(config=config, data_loader=self.data_loader, model=model)
        return tester.test()
