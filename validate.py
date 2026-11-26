"""Evaluate a trained CASA-YOLO detector on the validation or test split."""

import argparse
from pathlib import Path


VALIDATION_SETTINGS = {
    "weights": "runs/casa-train/weights/best.pt",
    "data": "datasets/M5-Malaria/data.yaml",
    "split": "val",
    "imgsz": 640,
    "batch": 4,
    "project": "runs",
    "name": "casa-val",
}


def validate(**overrides):
    settings = {**VALIDATION_SETTINGS, **overrides}
    weights = Path(settings.pop("weights")).expanduser()
    if not weights.is_file():
        raise FileNotFoundError(
            f"Checkpoint {weights} is missing. Run training.py first or pass --weights."
        )
    data = Path(settings["data"]).expanduser()
    if not data.is_file():
        raise FileNotFoundError(
            f"Dataset file {data} is missing. Set the dataset path with --data."
        )
    settings["data"] = str(data.resolve())
    settings["project"] = str(Path(settings["project"]).expanduser().resolve())

    from ultralytics import YOLO

    model = YOLO(str(weights.resolve()), task="detect")
    return model.val(**settings)


def add_validation_arguments(parser):
    parser.add_argument("--weights", help="Path to a trained CASA .pt checkpoint")
    parser.add_argument("--data", help="YOLO dataset file with splits and class names")
    parser.add_argument(
        "--split", choices=("val", "test"), help="Dataset split (default val)"
    )
    parser.add_argument("--imgsz", type=int, help="Input image size")
    parser.add_argument("--batch", type=int, help="Batch size")
    parser.add_argument("--device", help="Device, e.g. 0 or cpu")
    parser.add_argument("--workers", type=int, help="Data loader workers")
    parser.add_argument("--project", help="Output root")
    parser.add_argument("--name", help="Run directory name")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, argument_default=argparse.SUPPRESS
    )
    add_validation_arguments(parser)
    validate(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
