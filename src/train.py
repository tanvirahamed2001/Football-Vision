"""Fine-tune a YOLO football detector (ball / goalkeeper / player / referee).

Example (AWS GPU box):
    python -m src.train --data /data/data.yaml --model yolo11m.pt --imgsz 1280 \\
        --epochs 50 --batch 8 --project outputs/train --name football_1280 --device 0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from src.detect import get_device

METRIC_KEYS = {
    "precision": "metrics/precision(B)",
    "recall": "metrics/recall(B)",
    "mAP50": "metrics/mAP50(B)",
    "mAP50-95": "metrics/mAP50-95(B)",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fine-tune a YOLO football detector.")
    p.add_argument("--data", required=True, help="Ultralytics dataset YAML (e.g. /data/data.yaml)")
    p.add_argument("--model", default="yolo11m.pt", help="Starting weights")
    p.add_argument("--imgsz", type=int, default=1280, help="Training image size (pixels)")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--project", default="outputs/train", help="Directory for training runs")
    p.add_argument("--name", default="football_1280", help="Run name inside --project")
    p.add_argument(
        "--device",
        default=None,
        help='Override device: "0" / "cuda" / "0,1" for NVIDIA GPUs, "mps", "cpu". '
        "Default: get_device() (mps or cpu; pass --device 0 on a CUDA machine).",
    )
    return p.parse_args(argv)


def is_cuda_device(device: str) -> bool:
    d = device.strip().lower()
    return d.startswith("cuda") or d.replace(",", "").isdigit()


def build_train_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    """Keyword arguments for `YOLO.train`; AMP is enabled only on CUDA devices."""
    device = args.device if args.device else get_device()
    return {
        "data": args.data,
        "imgsz": args.imgsz,
        "epochs": args.epochs,
        "batch": args.batch,
        # Ultralytics nests a relative project under its own runs_dir/<task>/;
        # an absolute path keeps runs where --project says.
        "project": str(Path(args.project).resolve()),
        "name": args.name,
        "device": device,
        "amp": is_cuda_device(device),
    }


def _cuda_visible() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:  # pragma: no cover - torch import problems
        return False


def extract_metrics(results: Any, trainer: Any) -> dict[str, float]:
    """Validation metrics from the train() result, falling back to the trainer's."""
    source = getattr(results, "results_dict", None) or getattr(trainer, "metrics", None) or {}
    return {name: float(source[key]) for name, key in METRIC_KEYS.items() if key in source}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not Path(args.data).is_file():
        print(f"Error: dataset YAML not found: {args.data}", file=sys.stderr)
        return 1

    kwargs = build_train_kwargs(args)
    if args.device is None and kwargs["device"] == "cpu" and _cuda_visible():
        print(
            "Warning: a CUDA GPU is available but get_device() selected cpu. "
            "Pass --device 0 to train on the GPU.",
            file=sys.stderr,
        )
    print(f"Training {args.model} on {kwargs['device']} (amp={kwargs['amp']}) ...")

    from ultralytics import YOLO  # deferred: slow import

    model = YOLO(args.model)
    results = model.train(**kwargs)

    trainer = getattr(model, "trainer", None)
    best = Path(getattr(trainer, "best", "") or Path(args.project) / args.name / "weights" / "best.pt")
    print(f"best.pt: {best.resolve()}")
    metrics = extract_metrics(results, trainer)
    if metrics:
        for name, value in metrics.items():
            print(f"val {name}: {value:.4f}")
    else:
        print("val metrics: not reported by Ultralytics for this run")
    return 0


if __name__ == "__main__":
    sys.exit(main())
