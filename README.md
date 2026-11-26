# CASA-YOLO

Training, validation, and prediction code for *Cross-Level Adaptive Spatial Attention for Deep Feature Refinement in Peripheral Blood Smear Analysis*, built on Ultralytics 8.4.27.

## Install

Start in the directory containing this README. Use Python 3.10–3.12 and a fresh virtual environment. The commands below use Python 3.12.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Choose the PyTorch build for your machine. The experiments used PyTorch 2.5.1 with CUDA 12.1. [PyTorch installation commands](https://pytorch.org/get-started/previous-versions/#v251)

**NVIDIA GPU with CUDA 12.1 wheels**

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
```

**CPU**

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
```

Install the local package from the repository root.

```bash
python -m pip install -e .
```

## Prepare a detection dataset

Use `--data` to give `training.py` and `validate.py` the path to your dataset YAML. For dataset preparation, follow the [Ultralytics object detection dataset guide](https://docs.ultralytics.com/datasets/detect/#ultralytics-yolo-format).

## Train

Run the root-level script. The default dataset is `datasets/M5-Malaria/data.yaml`. Edit `TRAIN_SETTINGS` to change the dataset path or training parameters. [training.py](training.py)

```bash
python training.py
```

## Validate

From the repository root, run the following command to evaluate `runs/casa-train/weights/best.pt` on the `val` split of `datasets/M5-Malaria/data.yaml`. [validate.py](validate.py)

```bash
python validate.py
```

Validation reports precision, recall, mAP50, and mAP50–95. It saves plots under `runs/casa-val/`. Use `--split test` to evaluate the held-out test set with a specific checkpoint and dataset.

```bash
python validate.py --weights runs/casa-train/weights/best.pt --data datasets/M5-Malaria/data.yaml --split test
```

## Predict

From the repository root, run the following command to apply the same checkpoint to all images in `datasets/M5-Malaria/images/test/`. Annotated images are saved under `runs/casa-predict/`. [predict.py](predict.py)

```bash
python predict.py
```

Use `--source` for a single image, another directory, or a video. Use `--conf` to change the minimum confidence for displayed boxes.

```bash
python predict.py --weights runs/casa-train/weights/best.pt --source path/to/slide.png --conf 0.25
```

For all available options, run `python validate.py --help` or `python predict.py --help`.

## License

The source distribution includes the Ultralytics AGPL license. [License](LICENSE)