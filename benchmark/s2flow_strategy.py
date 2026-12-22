
from omegaconf import OmegaConf

from benchmark.model_tester import S2FlowModelTester
from benchmark.strategy import Strategy
from s2flow.models import get_sr_model


class S2FlowStrategy(Strategy):
    def execute(self):
        print ("Executing S2Flow strategy...")

        config = OmegaConf.load(self.config_path)

        model = get_sr_model(config)

        model_tester = S2FlowModelTester(config=config, data_loader=self.data_loader, model=model)
        return model_tester.test()
