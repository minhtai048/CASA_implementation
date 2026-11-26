# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from pathlib import Path

from ultralytics.engine.model import Model
from ultralytics.models.yolo import detect
from ultralytics.nn.tasks import DetectionModel


class YOLO(Model):
    """Ultralytics model interface for CASA object detection."""

    def __init__(self, model: str | Path = "yolo11l-casa.yaml", task: str | None = None, verbose: bool = False):
        super().__init__(model=model, task=task, verbose=verbose)

    @property
    def task_map(self) -> dict:
        return {
            "detect": {
                "model": DetectionModel,
                "trainer": detect.DetectionTrainer,
                "validator": detect.DetectionValidator,
                "predictor": detect.DetectionPredictor,
            }
        }
