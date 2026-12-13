"""Unsupervised two-team clustering from jersey colours (K-Means in CIE LAB)."""

from __future__ import annotations

from collections import Counter, deque

import cv2
import numpy as np
from sklearn.cluster import KMeans

from src.scene_filter import PITCH_GREEN_LOWER, PITCH_GREEN_UPPER

TORSO_Y = (0.15, 0.50)  # fraction of box height
TORSO_X = (0.20, 0.80)  # fraction of box width
MIN_CROP_SIDE = 4
MIN_NON_GREEN_FRACTION = 0.10
VOTE_HISTORY = 15
# Cluster on chroma only. Lightness (L) swings with shadow, blur and player size far
# more than kit colour does; on data/clip_30fps.mp4 full-LAB K-Means matched 3/6
# labelled warm-up tracks to the right team, A/B-only matched 6/6.
CHROMA = slice(1, 3)


def extract_jersey_color(frame: np.ndarray, bbox) -> np.ndarray | None:
    """Median CIE LAB colour of the upper-centre torso of an xyxy `bbox`.

    Green pitch pixels are masked out; if fewer than 10% of the crop remains
    (e.g. a green kit), all torso pixels are used instead. Returns None when the
    crop is empty or smaller than 4x4 pixels.
    """
    x1, y1, x2, y2 = (float(v) for v in bbox)
    w, h = x2 - x1, y2 - y1
    fh, fw = frame.shape[:2]
    cx1 = max(int(round(x1 + TORSO_X[0] * w)), 0)
    cx2 = min(int(round(x1 + TORSO_X[1] * w)), fw)
    cy1 = max(int(round(y1 + TORSO_Y[0] * h)), 0)
    cy2 = min(int(round(y1 + TORSO_Y[1] * h)), fh)
    if cx2 - cx1 < MIN_CROP_SIDE or cy2 - cy1 < MIN_CROP_SIDE:
        return None

    crop = frame[cy1:cy2, cx1:cx2]
    pixels = crop.reshape(-1, 3)
    green = cv2.inRange(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV), PITCH_GREEN_LOWER, PITCH_GREEN_UPPER)
    keep = green.reshape(-1) == 0
    if keep.mean() >= MIN_NON_GREEN_FRACTION:
        pixels = pixels[keep]

    lab = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3)
    return np.median(lab, axis=0).astype(np.float32)


def lab_to_bgr(lab: np.ndarray) -> tuple[int, int, int]:
    """Convert one OpenCV 8-bit LAB vector to a BGR tuple."""
    px = np.clip(np.round(lab), 0, 255).astype(np.uint8).reshape(1, 1, 3)
    b, g, r = cv2.cvtColor(px, cv2.COLOR_LAB2BGR).reshape(3)
    return int(b), int(g), int(r)


class TeamClassifier:
    """Cluster players into two teams by jersey chroma (LAB A/B), smoothed per track."""

    def __init__(self, history: int = VOTE_HISTORY) -> None:
        self.history = history
        self.kmeans: KMeans | None = None
        self._cluster_to_team = np.arange(2)
        self.team_colors_bgr: list[tuple[int, int, int]] = []
        self._votes: dict[int, deque[int]] = {}
        self._decided: dict[int, int] = {}

    @property
    def is_fitted(self) -> bool:
        return self.kmeans is not None

    def fit(self, colors: list[np.ndarray]) -> None:
        samples = np.asarray([c for c in colors if c is not None], dtype=np.float32).reshape(-1, 3)
        chroma = samples[:, CHROMA]
        if len(np.unique(chroma, axis=0)) < 2:
            raise ValueError("Need at least 2 distinct colours to fit 2 teams")
        kmeans = KMeans(n_clusters=2, n_init=10, random_state=42).fit(chroma)
        # K-Means cluster indices are arbitrary and can swap with sample order, so
        # T0/T1 would flip between runs. Name teams by sorted centroid (A, then B):
        # T0 is the team with the lower A (greener / less red) chroma.
        centres = kmeans.cluster_centers_
        team_order = np.lexsort((centres[:, 1], centres[:, 0]))  # cluster index per team
        self._cluster_to_team = np.argsort(team_order)
        self.kmeans = kmeans
        # Display colour: cluster A/B centroid with the members' median lightness.
        self.team_colors_bgr = [
            lab_to_bgr(np.r_[np.median(samples[kmeans.labels_ == k, 0]), centres[k]])
            for k in team_order
        ]

    def predict(self, color: np.ndarray) -> int:
        if self.kmeans is None:
            raise RuntimeError("TeamClassifier.fit must be called before predict")
        sample = np.asarray(color, dtype=np.float32).reshape(1, 3)[:, CHROMA]
        return int(self._cluster_to_team[self.kmeans.predict(sample)[0]])

    def assign_track_team(self, track_id: int, color: np.ndarray) -> int:
        """Record this frame's prediction for `track_id`; return the majority team.

        On a tied vote the track keeps its previous team, so one noisy frame
        cannot flip an established assignment.
        """
        votes = self._votes.setdefault(track_id, deque(maxlen=self.history))
        votes.append(self.predict(color))
        counts = Counter(votes)
        if counts[0] == counts[1]:
            team = self._decided.get(track_id, votes[-1])
        else:
            team = 0 if counts[0] > counts[1] else 1
        self._decided[track_id] = team
        return team

    def team_of(self, track_id: int) -> int | None:
        """Current majority team for `track_id`, or None if it has no votes yet."""
        return self._decided.get(track_id)

    def reset_votes(self) -> None:
        """Forget per-track history (e.g. after a camera cut); keep team centroids."""
        self._votes.clear()
        self._decided.clear()
