"""Train the final CASA-YOLO detector or resume an interrupted run."""

import argparse
from pathlib import Path


# Edit these settings to run this file directly with your dataset.
TRAIN_SETTINGS = {
    "data": "datasets/M5-Malaria/data.yaml",
    "project": "runs",
    "name": "casa-train",
    "epochs": 100,
    "imgsz": 640,
    "batch": 4,
    "optimizer": "SGD",
    "lr0": 0.01,
    "weight_decay": 0.005,
    "pretrained": False,
    # Use the original images with fixed-size letterbox preprocessing.
    "multi_scale": 0.0,
    "hsv_h": 0.0,
    "hsv_s": 0.0,
    "hsv_v": 0.0,
    "degrees": 0.0,
    "translate": 0.0,
    "scale": 0.0,
    "shear": 0.0,
    "perspective": 0.0,
    "flipud": 0.0,
    "fliplr": 0.0,
    "bgr": 0.0,
    "mosaic": 0.0,
    "close_mosaic": 0,
    "mixup": 0.0,
    "cutmix": 0.0,
    "copy_paste": 0.0,
    "augmentations": [],
}


def train(**overrides):
    from ultralytics import YOLO
    from ultralytics.utils import ROOT

    settings = {**TRAIN_SETTINGS, **overrides}
    data = Path(settings["data"]).expanduser()
    if not data.is_file():
        raise FileNotFoundError(
            f"Dataset file {data} is missing. Set TRAIN_SETTINGS['data'] or pass --data."
        )
    settings["data"] = str(data.resolve())
    settings["project"] = str(Path(settings["project"]).expanduser().resolve())
    model = YOLO(ROOT / "cfg/models/11/yolo11l-casa.yaml", task="detect")
    return model.train(**settings)


def resume_training(weights, **overrides):
    from ultralytics import YOLO

    path = Path(weights).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint file {path} is missing.")
    model = YOLO(str(path.resolve()), task="detect")
    return model.train(
        resume=True, augmentations=TRAIN_SETTINGS["augmentations"], **overrides
    )


def add_training_arguments(parser):
    parser.add_argument("--data", help="YOLO dataset file (splits and class names)")
    parser.add_argument("--epochs", type=int, help="Training epochs")
    parser.add_argument("--batch", type=int, help="Batch size")
    parser.add_argument("--imgsz", type=int, help="Input image size")
    parser.add_argument("--device", help="Device, e.g. 0 or cpu")
    parser.add_argument("--workers", type=int, help="Data loader workers")
    parser.add_argument("--seed", type=int, help="Training seed")
    parser.add_argument("--project", help="Output root")
    parser.add_argument("--name", help="Run directory name")
    parser.add_argument(
        "--no-amp", action="store_false", dest="amp", help="Train in full precision"
    )
    parser.add_argument(
        "--resume", metavar="LAST_PT", help="Continue training from this checkpoint"
    )


def run_training(parser, options):
    checkpoint = options.pop("resume", None)
    if checkpoint is None:
        train(**options)
    else:
        unsupported = options.keys() - {"device", "workers", "batch", "imgsz"}
        if unsupported:
            parser.error(
                "With --resume, use --device, --workers, --batch, or --imgsz. "
                "Other training settings come from the checkpoint."
            )
        resume_training(checkpoint, **options)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, argument_default=argparse.SUPPRESS
    )
    add_training_arguments(parser)
    run_training(parser, vars(parser.parse_args()))


if __name__ == "__main__":
    main()
