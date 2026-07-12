import argparse
import yaml


def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def parse_args():

    config = load_config("configs/config.yaml")

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--batch_size",
        type=int,
        default=config["train"]["batch_size"]
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=config["train"]["lr"]
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=config["train"]["epochs"]
    )

    parser.add_argument(
        "--dataset_path",
        default=config["data"]["path"]
    )

    args = parser.parse_args()

    cfg = config

    cfg["train"]["batch_size"] = args.batch_size
    cfg["train"]["lr"] = args.lr
    cfg["train"]["epochs"] = args.epochs
    cfg["data"]["path"] = args.dataset_path

    return cfg