"""Phase 1: person + ball detection on a video with YOLO, annotated with supervision."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import supervision as sv
import torch

PERSON_CLASS_ID = 0
BALL_CLASS_ID = 32
TARGET_CLASSES = [PERSON_CLASS_ID, BALL_CLASS_ID]
DEFAULT_OUTPUT_DIR = Path("outputs")


def get_device() -> str:
    """Return "mps" on Apple Silicon when available, otherwise "cpu". Never CUDA."""
    return "mps" if torch.backends.mps.is_available() else "cpu"


def default_output_path(video_path: str | Path) -> Path:
    return DEFAULT_OUTPUT_DIR / f"{Path(video_path).stem}_detected.mp4"


def detect_video(
    video_path: str | Path,
    output_path: str | Path | None = None,
    model_name: str = "yolo11n.pt",
    conf: float = 0.25,
    max_frames: int | None = None,
) -> dict:
    """Run person/ball detection on every frame and write an annotated mp4.

    Returns measured metrics for the run.
    Raises FileNotFoundError if the video is missing, ValueError if it is unreadable.
    """
    from ultralytics import YOLO  # deferred: slow import

    video_path = Path(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        cap.release()
        raise ValueError(f"Video has invalid dimensions: {video_path}")
    if fps <= 0:
        fps = 25.0  # container lacks FPS metadata; pick a sane default

    output_path = Path(output_path) if output_path else default_output_path(video_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        cap.release()
        raise ValueError(f"Could not open video writer: {output_path}")

    device = get_device()
    model = YOLO(model_name)
    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()

    frames_processed = 0
    person_detections = 0
    ball_detections = 0
    frames_with_ball = 0

    start = time.perf_counter()
    try:
        while max_frames is None or frames_processed < max_frames:
            ok, frame = cap.read()
            if not ok:
                break

            result = model.predict(
                frame, device=device, conf=conf, classes=TARGET_CLASSES, verbose=False
            )[0]
            detections = sv.Detections.from_ultralytics(result)

            n_person = int((detections.class_id == PERSON_CLASS_ID).sum())
            n_ball = int((detections.class_id == BALL_CLASS_ID).sum())
            person_detections += n_person
            ball_detections += n_ball
            frames_with_ball += int(n_ball > 0)

            labels = [
                f"{result.names[int(cid)]} {c:.2f}"
                for cid, c in zip(detections.class_id, detections.confidence)
            ]
            annotated = box_annotator.annotate(scene=frame.copy(), detections=detections)
            annotated = label_annotator.annotate(
                scene=annotated, detections=detections, labels=labels
            )
            writer.write(annotated)
            frames_processed += 1
    finally:
        cap.release()
        writer.release()
    elapsed = time.perf_counter() - start

    return {
        "device": device,
        "frames_processed": frames_processed,
        "elapsed_sec": round(elapsed, 3),
        "avg_fps": round(frames_processed / elapsed, 2) if elapsed > 0 else 0.0,
        "person_detections": person_detections,
        "ball_detections": ball_detections,
        "frames_with_ball": frames_with_ball,
        "output_path": str(output_path),
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Detect players and ball in a football video.")
    p.add_argument("--video", required=True, help="Path to input video")
    p.add_argument("--output", default=None, help="Output mp4 path")
    p.add_argument("--model", default="yolo11n.pt", help="Ultralytics model weights")
    p.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    p.add_argument("--max-frames", type=int, default=None, help="Stop after N frames")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        metrics = detect_video(
            args.video,
            output_path=args.output,
            model_name=args.model,
            conf=args.conf,
            max_frames=args.max_frames,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    for key, value in metrics.items():
        print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
