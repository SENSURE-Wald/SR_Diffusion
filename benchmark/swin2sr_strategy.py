from omegaconf import OmegaConf

from benchmark.model_tester import LightningModelTester
from benchmark.strategy import Strategy
from opensr_model.transformer.swin2sr_enh import SWIN2SRLightning


class Swin2SRStrategy(Strategy):
    def execute(self):
        print ("Executing Swin2SR strategy...")

        config = OmegaConf.load(self.config_path)

        ddconfig = config.transformer_config
        testing_config = self.testing_config
    
        model = SWIN2SRLightning(ddconfig, metrics=testing_config.metrics)
        
        model_tester = LightningModelTester(config, self.data_loader, model=model)
        model_tester.prepare_checkpoint()
        return model_tester.test()
