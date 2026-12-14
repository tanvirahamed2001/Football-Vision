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
# Outliers (goalkeeper / referee kits) are judged in full LAB against each team's
# own spread, not by chroma distance alone: on data/mbappe_goal1_10s.mp4 the white
# keeper's A/B sat 6.5 units from the dark Madrid centroid (inside the cluster;
# only L differs), while Arsenal's red/white kit spreads widely in A, so a single
# chroma threshold missed the keeper and flagged Arsenal outfielders. Per team, a
# colour's distance is sqrt(sum(((LAB - median) / robust_std)^2)); a colour farther
# than OUTLIER_MARGIN x the OUTLIER_PERCENTILE of the warm-up samples' distances
# from both teams is an outlier. The bare percentile would by construction reject
# ~10% of genuine observations, hence the margin. Team assignment itself stays on
# A/B chroma (see CHROMA).
OUTLIER_PERCENTILE = 90.0
OUTLIER_MARGIN = 1.5
SCALE_FLOOR = 2.0  # LAB units added to each robust std so a uniform kit can't give ~0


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

    def __init__(
        self, history: int = VOTE_HISTORY, outlier_percentile: float = OUTLIER_PERCENTILE
    ) -> None:
        self.history = history
        self.outlier_percentile = outlier_percentile
        self.outlier_threshold: float | None = None
        self._team_stats: list[tuple[np.ndarray, np.ndarray]] = []  # (median, scale) per team
        self.kmeans: KMeans | None = None
        self._cluster_to_team = np.arange(2)
        self.team_colors_bgr: list[tuple[int, int, int]] = []
        self._votes: dict[int, deque[int]] = {}
        self._decided: dict[int, int] = {}
        self._observations: Counter[int] = Counter()
        self._outliers: Counter[int] = Counter()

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
        self._team_stats = []
        for k in team_order:
            members = samples[kmeans.labels_ == k]
            med = np.median(members, axis=0)
            mad = np.median(np.abs(members - med), axis=0)
            self._team_stats.append((med, 1.4826 * mad + SCALE_FLOOR))
        self.outlier_threshold = OUTLIER_MARGIN * float(
            np.percentile(self._outlier_distance(samples), self.outlier_percentile)
        )

    def predict(self, color: np.ndarray) -> int:
        return self.predict_with_distance(color)[0]

    def _outlier_distance(self, samples: np.ndarray) -> np.ndarray:
        """Spread-normalised LAB distance of each sample to the nearer team."""
        samples = np.asarray(samples, dtype=np.float32).reshape(-1, 3)
        per_team = [np.linalg.norm((samples - med) / scale, axis=1) for med, scale in self._team_stats]
        return np.min(np.stack(per_team, axis=1), axis=1)

    def predict_with_distance(self, color: np.ndarray) -> tuple[int, float]:
        """Nearest team by chroma, and the colour's outlier distance: its
        spread-normalised LAB distance to the nearer team's warm-up kit colours."""
        if self.kmeans is None:
            raise RuntimeError("TeamClassifier.fit must be called before predict")
        sample = np.asarray(color, dtype=np.float32).reshape(1, 3)
        team = int(self._cluster_to_team[self.kmeans.predict(sample[:, CHROMA])[0]])
        return team, float(self._outlier_distance(sample)[0])

    def is_outlier(self, color: np.ndarray) -> bool:
        """True when `color` is farther from both teams' kits than `outlier_threshold`:
        likely a goalkeeper / referee rather than an outfield player."""
        _, dist = self.predict_with_distance(color)
        return self.outlier_threshold is not None and dist > self.outlier_threshold

    def assign_track_team(self, track_id: int, color: np.ndarray) -> int | None:
        """Record this frame's prediction for `track_id`; return the majority team.

        On a tied vote the track keeps its previous team, so one noisy frame
        cannot flip an established assignment. Outlier colours cast no vote (they
        are counted for `role_of`); the track keeps its current team, or None if
        it never had a non-outlier observation.
        """
        self._observations[track_id] += 1
        team, dist = self.predict_with_distance(color)
        if self.outlier_threshold is not None and dist > self.outlier_threshold:
            self._outliers[track_id] += 1
            return self._decided.get(track_id)
        votes = self._votes.setdefault(track_id, deque(maxlen=self.history))
        votes.append(team)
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

    def role_of(self, track_id: int) -> str:
        """"other" (goalkeeper / referee / non-player) when most of the track's
        observed colours were outliers, else "player"."""
        n = self._observations[track_id]
        return "other" if n and self._outliers[track_id] * 2 > n else "player"

    def reset_votes(self) -> None:
        """Forget per-track history (e.g. after a camera cut); keep team centroids."""
        self._votes.clear()
        self._decided.clear()
        self._observations.clear()
        self._outliers.clear()
