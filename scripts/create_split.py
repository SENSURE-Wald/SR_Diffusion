"""
    Script creates files with paths to training files. 
    Splits are randomly generated according to parameters.
"""
import argparse
import math
import random
from pathlib import Path

parser = argparse.ArgumentParser()

parser.add_argument("INPUT", type=Path)
parser.add_argument("OUTPUT", type=Path)
parser.add_argument("--train", help="Fraction of training data in [0, 1]", default=0.8, type=float)
parser.add_argument("--test", help="Fraction of testing data in [0, 1]", default=0.1, type=float)
parser.add_argument("--val", help="Fraction of validationb data in [0, 1]", default=0.1, type=float)
parser.add_argument("--seed", type=int, default=None, help="Seed for reproducable distribution.")


args = parser.parse_args()

if not math.isclose(args.train + args.test + args.val, 1.0):
    raise ValueError("train + test + val fractions should be equal to 1.")

if __name__ == "__main__":
    fileargs = {"train":"train_split.txt", "val":"val_split.txt", "test":"test_split.txt"}

    remaining = set(args.INPUT.glob("*.tif"))
    file_count = len(remaining)
    print(f"{file_count} total files found in {args.INPUT}")

    rng = random.Random(args.seed)

    for filearg in fileargs:
        symlink_file = fileargs.get(filearg)
        splitted = set(rng.sample(sorted(remaining), math.floor(file_count * getattr(args, filearg))))
        remaining = remaining - splitted

        print(f"Writing {len(splitted)} samples to {args.OUTPUT / symlink_file}")

        with open(args.OUTPUT / symlink_file, "w") as f:
            f.write("\n".join(map(str, splitted)))

    print(f"Remaining {len(remaining)} become test samples.")
    
    # rest become test splits
    with open(args.OUTPUT / fileargs.get("test"), "a") as f:
        f.write("\n" + "\n".join(map(str, remaining)))