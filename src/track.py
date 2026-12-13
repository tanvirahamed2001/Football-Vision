"""Phase 2: BoT-SORT player tracking with broadcast shot filtering."""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import supervision as sv

from src.detect import PERSON_CLASS_ID, TARGET_CLASSES, get_device
from src.scene_filter import is_camera_cut, is_wide_play_frame

DEFAULT_OUTPUT_DIR = Path("outputs")
TRACE_LENGTH = 30  # frames of trail drawn behind each player


def default_output_path(video_path: str | Path) -> Path:
    return DEFAULT_OUTPUT_DIR / f"{Path(video_path).stem}_tracked.mp4"


def reset_tracker(model) -> None:
    """Clear all tracker state (tracks, Kalman filter, camera motion) after a cut.

    Ultralytics' `reset()` also restarts IDs at 1, which would hand earlier IDs to
    new players. Keep the ID counter running so every ID stays unique in the clip.
    """
    predictor = getattr(model, "predictor", None)
    for tracker in getattr(predictor, "trackers", None) or []:
        ids = getattr(tracker, "_ids", None)
        tracker.reset()
        if ids is not None:
            tracker._ids = ids


def _draw_non_play_label(frame: np.ndarray) -> np.ndarray:
    out = frame.copy()
    text, font, scale, thickness = "NON-PLAY", cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    x, y, pad = 12, 12, 6
    overlay = out.copy()
    cv2.rectangle(overlay, (x, y), (x + tw + 2 * pad, y + th + 2 * pad), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.4, out, 0.6, 0, dst=out)
    cv2.putText(out, text, (x + pad, y + th + pad), font, scale, (200, 200, 200), thickness, cv2.LINE_AA)
    return out


def track_video(
    video_path: str | Path,
    output_path: str | Path | None = None,
    model_name: str = "yolo11n.pt",
    conf: float = 0.25,
    tracker: str = "botsort.yaml",
    filter_scenes: bool = True,
    max_frames: int | None = None,
) -> dict:
    """Track players and ball through a video and write an annotated mp4.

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
        fps = 25.0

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
    trace_annotator = sv.TraceAnnotator(trace_length=TRACE_LENGTH)

    frames_processed = 0
    wide_play_frames = 0
    non_play_frames = 0
    camera_cuts = 0
    player_track_frames: Counter[int] = Counter()  # track id -> wide-play frames seen
    prev_frame = None

    start = time.perf_counter()
    try:
        while max_frames is None or frames_processed < max_frames:
            ok, frame = cap.read()
            if not ok:
                break

            if filter_scenes and is_camera_cut(prev_frame, frame):
                camera_cuts += 1
                reset_tracker(model)
                trace_annotator = sv.TraceAnnotator(trace_length=TRACE_LENGTH)
            prev_frame = frame

            result = model.track(
                frame,
                persist=True,
                tracker=tracker,
                classes=TARGET_CLASSES,
                conf=conf,
                device=device,
                verbose=False,
            )[0]
            detections = sv.Detections.from_ultralytics(result)
            person_boxes = detections.xyxy[detections.class_id == PERSON_CLASS_ID]

            if filter_scenes and not is_wide_play_frame(frame, person_boxes):
                non_play_frames += 1
                writer.write(_draw_non_play_label(frame))
                frames_processed += 1
                continue

            wide_play_frames += 1
            annotated = frame.copy()
            # Ultralytics returns only confirmed tracks; tracker_id is None when there are none.
            if detections.tracker_id is not None and len(detections):
                tracked = detections
                for cid, tid in zip(tracked.class_id, tracked.tracker_id):
                    if cid == PERSON_CLASS_ID:
                        player_track_frames[int(tid)] += 1
                labels = [
                    f"#{int(tid)}" if cid == PERSON_CLASS_ID else "ball"
                    for cid, tid in zip(tracked.class_id, tracked.tracker_id)
                ]
                annotated = trace_annotator.annotate(scene=annotated, detections=tracked)
                annotated = box_annotator.annotate(scene=annotated, detections=tracked)
                annotated = label_annotator.annotate(
                    scene=annotated, detections=tracked, labels=labels
                )
            writer.write(annotated)
            frames_processed += 1
    finally:
        cap.release()
        writer.release()
    elapsed = time.perf_counter() - start

    lengths = list(player_track_frames.values())
    return {
        "device": device,
        "frames_processed": frames_processed,
        "wide_play_frames": wide_play_frames,
        "non_play_frames": non_play_frames,
        "camera_cuts": camera_cuts,
        "elapsed_sec": round(elapsed, 3),
        "avg_fps": round(frames_processed / elapsed, 2) if elapsed > 0 else 0.0,
        "unique_track_ids": len(player_track_frames),
        "avg_track_length_frames": round(float(np.mean(lengths)), 2) if lengths else 0.0,
        "output_path": str(output_path),
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Track players and ball in a football video.")
    p.add_argument("--video", required=True, help="Path to input video")
    p.add_argument("--output", default=None, help="Output mp4 path")
    p.add_argument("--model", default="yolo11n.pt", help="Ultralytics model weights")
    p.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    p.add_argument("--tracker", default="botsort.yaml", help="Ultralytics tracker config")
    p.add_argument(
        "--no-scene-filter",
        dest="filter_scenes",
        action="store_false",
        help="Track every frame; skip camera-cut and wide-play filtering",
    )
    p.add_argument("--max-frames", type=int, default=None, help="Stop after N frames")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        metrics = track_video(
            args.video,
            output_path=args.output,
            model_name=args.model,
            conf=args.conf,
            tracker=args.tracker,
            filter_scenes=args.filter_scenes,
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
