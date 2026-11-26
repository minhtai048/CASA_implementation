# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from .backends.pytorch import PyTorchBackend


def check_class_names(names: list | dict) -> dict[int, str]:
    """Check class names and convert to dict format if needed.

    Args:
        names (list | dict): Class names as list or dict format.

    Returns:
        (dict): Class names in dict format with integer keys and string values.

    Raises:
        KeyError: If class indices are invalid for the dataset size.
    """
    if isinstance(names, list):  # names is a list
        names = dict(enumerate(names))  # convert to dict
    if isinstance(names, dict):
        # Convert 1) string keys to int, i.e. '0' to 0, and non-string values to strings, i.e. True to 'True'
        names = {int(k): str(v) for k, v in names.items()}
        n = len(names)
        if max(names.keys()) >= n:
            raise KeyError(
                f"{n}-class dataset requires class indices 0-{n - 1}, but you have invalid class indices "
                f"{min(names.keys())}-{max(names.keys())} defined in your dataset YAML."
            )
    return names


def default_class_names(data: str | Path | None = None) -> dict[int, str]:
    """Load class names from a YAML file or return numerical class names.

    Args:
        data (str | Path, optional): Path to YAML file containing class names.

    Returns:
        (dict): Dictionary mapping class indices to class names.
    """
    if data:
        try:
            from ultralytics.utils import YAML
            from ultralytics.utils.checks import check_yaml

            return YAML.load(check_yaml(data))["names"]
        except Exception:
            pass
    return {i: f"class{i}" for i in range(999)}  # return default if above errors


class AutoBackend(nn.Module):
    """Run a native PyTorch detector for the predictor and validator."""

    @torch.no_grad()
    def __init__(
        self,
        model: str | Path | nn.Module,
        device: torch.device = torch.device("cpu"),
        dnn: bool = False,
        data: str | Path | None = None,
        fp16: bool = False,
        fuse: bool = True,
        verbose: bool = True,
    ):
        super().__init__()
        if not isinstance(model, nn.Module) and Path(model).suffix.lower() != ".pt":
            raise ValueError(f"CASA inference expects a PyTorch .pt checkpoint, received {model}")
        self.format = "pt"
        self.nhwc = False
        self.backend = PyTorchBackend(model, device=device, fp16=fp16, fuse=fuse, verbose=verbose)
        self.backend.names = check_class_names(self.backend.names or default_class_names(data))

    def __getattr__(self, name: str) -> Any:
        """Delegate attribute access to the backend.

        This allows AutoBackend to transparently expose backend attributes
        without explicit copying.

        Args:
            name: Attribute name to look up.

        Returns:
            The attribute value from the backend.

        Raises:
            AttributeError: If the attribute is not found in backend.
        """
        if "backend" in self.__dict__ and hasattr(self.backend, name):
            return getattr(self.backend, name)
        return super().__getattr__(name)

    def forward(self, im, augment=False, visualize=False, embed=None, **kwargs):
        if self.backend.fp16 and im.dtype != torch.float16:
            im = im.half()
        output = self.backend.forward(im, augment=augment, visualize=visualize, embed=embed, **kwargs)
        if isinstance(output, (list, tuple)):
            return output[0] if len(output) == 1 else list(output)
        return output

    def warmup(self, imgsz: tuple[int, int, int, int] = (1, 3, 640, 640)):
        from ultralytics.utils.nms import non_max_suppression

        if self.device.type != "cpu":
            dtype = torch.half if self.fp16 else torch.float
            self.forward(torch.empty(*imgsz, dtype=dtype, device=self.device))
            warmup_boxes = torch.rand(1, 84, 16, device=self.device)
            warmup_boxes[:, :4] *= imgsz[-1]
            non_max_suppression(warmup_boxes)
