"""Run CASA-YOLO detection and save annotated images or video."""

import argparse
from pathlib import Path


PREDICTION_SETTINGS = {
    "weights": "runs/casa-train/weights/best.pt",
    "source": "datasets/M5-Malaria/images/test",
    "conf": 0.25,
    "imgsz": 640,
    "project": "runs",
    "name": "casa-predict",
}


def predict(**overrides):
    settings = {**PREDICTION_SETTINGS, **overrides}
    weights = Path(settings.pop("weights")).expanduser()
    if not weights.is_file():
        raise FileNotFoundError(
            f"Checkpoint {weights} is missing. Run training.py first or pass --weights."
        )
    settings["project"] = str(Path(settings["project"]).expanduser().resolve())

    from ultralytics import YOLO

    model = YOLO(str(weights.resolve()), task="detect")
    # Iterating saves each result as it is produced, including for long videos.
    for _ in model.predict(save=True, stream=True, **settings):
        pass


def add_prediction_arguments(parser):
    parser.add_argument("--weights", help="Path to a trained CASA .pt checkpoint")
    parser.add_argument("--source", help="An image, directory of images, or video")
    parser.add_argument(
        "--conf", type=float, help="Minimum confidence to display (default 0.25)"
    )
    parser.add_argument("--imgsz", type=int, help="Input image size")
    parser.add_argument("--device", help="Device, e.g. 0 or cpu")
    parser.add_argument("--project", help="Output root")
    parser.add_argument("--name", help="Run directory name")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, argument_default=argparse.SUPPRESS
    )
    add_prediction_arguments(parser)
    predict(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
