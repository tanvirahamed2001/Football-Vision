"""Broadcast shot filtering: detect hard camera cuts and wide in-play frames."""

from __future__ import annotations

import cv2
import numpy as np

# OpenCV HSV: H in [0, 180), S and V in [0, 256).
HIST_BINS = [50, 60]  # hue, saturation
HIST_RANGES = [0, 180, 0, 256]
PITCH_GREEN_LOWER = np.array([35, 40, 40], dtype=np.uint8)
PITCH_GREEN_UPPER = np.array([85, 255, 255], dtype=np.uint8)


def _hs_histogram(frame: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, HIST_BINS, HIST_RANGES)
    cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)
    return hist


def is_camera_cut(
    prev_frame: np.ndarray | None, curr_frame: np.ndarray | None, threshold: float = 0.5
) -> bool:
    """Return True if the hue/saturation histogram correlation between two
    consecutive frames drops below `threshold` (a hard camera cut).

    Correlation is ~1.0 within the same shot and falls sharply across a cut.
    Returns False when either frame is missing (e.g. the first frame).
    """
    if prev_frame is None or curr_frame is None:
        return False
    correlation = cv2.compareHist(
        _hs_histogram(prev_frame), _hs_histogram(curr_frame), cv2.HISTCMP_CORREL
    )
    return correlation < threshold


def green_ratio(frame: np.ndarray) -> float:
    """Fraction of pixels whose HSV value falls in the pitch-green range."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, PITCH_GREEN_LOWER, PITCH_GREEN_UPPER)
    return float(np.count_nonzero(mask)) / mask.size


def is_wide_play_frame(
    frame: np.ndarray,
    person_boxes: np.ndarray,
    green_ratio_min: float = 0.25,
    min_players: int = 4,
    max_box_height_ratio: float = 0.45,
) -> bool:
    """Return True for a wide in-play shot.

    `person_boxes` is an (N, 4) array of xyxy boxes for detected people. A frame
    qualifies when enough of it is pitch green, at least `min_players` people are
    visible, and their median box height is small relative to the frame (which
    rules out close-ups, crowd shots and full-screen graphics).
    """
    boxes = np.asarray(person_boxes, dtype=float).reshape(-1, 4)
    if len(boxes) < min_players:
        return False
    if green_ratio(frame) < green_ratio_min:
        return False
    median_height = float(np.median(boxes[:, 3] - boxes[:, 1]))
    return median_height <= max_box_height_ratio * frame.shape[0]
