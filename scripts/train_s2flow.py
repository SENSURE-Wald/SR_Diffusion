import argparse
from pathlib import Path

from omegaconf import OmegaConf

from s2flow.cli import train_sr_model


def run_training(config):
    train_sr_model(config)

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--config", type=Path, default=Path(__file__).resolve().parents[1] / "s2flow/configs/config_s2flow_srtrain.yaml")
    args = parser.parse_args(argv)

    config = OmegaConf.load(args.config)

    run_training(config)

if __name__ == "__main__":
    main()