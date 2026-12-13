import csv
import json

import cv2
import numpy as np
import pytest

from src.track import main, track_video, warmup_frame_count

EXPECTED_KEYS = {
    "device",
    "frames_processed",
    "wide_play_frames",
    "non_play_frames",
    "camera_cuts",
    "elapsed_sec",
    "avg_fps",
    "unique_track_ids",
    "avg_track_length_frames",
    "output_path",
}


def _make_dummy_video(path, n_frames=10, width=640, height=360, fps=25.0):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    assert writer.isOpened()
    for i in range(n_frames):
        frame = np.full((height, width, 3), (40, 140, 40), dtype=np.uint8)
        cv2.circle(frame, (50 + i * 50, height // 2), 8, (255, 255, 255), -1)
        writer.write(frame)
    writer.release()
    return path


def test_track_video_writes_output(tmp_path):
    video = _make_dummy_video(tmp_path / "dummy.mp4")
    out = tmp_path / "dummy_tracked.mp4"

    metrics = track_video(video, output_path=out, filter_scenes=False)

    assert EXPECTED_KEYS <= metrics.keys()
    assert metrics["device"] in {"mps", "cpu"}
    assert metrics["frames_processed"] == 10
    assert metrics["wide_play_frames"] == 10
    assert metrics["non_play_frames"] == 0
    assert metrics["camera_cuts"] == 0
    assert metrics["output_path"] == str(out)

    assert out.exists()
    cap = cv2.VideoCapture(str(out))
    assert cap.isOpened()
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 10
    cap.release()


def test_track_video_with_scene_filter_marks_empty_pitch_non_play(tmp_path):
    # No people in the dummy clip, so every frame fails the min-players check.
    video = _make_dummy_video(tmp_path / "dummy.mp4", n_frames=5)
    metrics = track_video(video, output_path=tmp_path / "o.mp4", filter_scenes=True)
    assert metrics["non_play_frames"] == 5
    assert metrics["wide_play_frames"] == 0
    assert metrics["unique_track_ids"] == 0


def test_cli_exits_cleanly_on_missing_video(tmp_path, capsys):
    assert main(["--video", str(tmp_path / "nope.mp4")]) == 1
    assert "Video not found" in capsys.readouterr().err


def test_track_video_with_team_classification_returns_team_metrics(tmp_path):
    video = _make_dummy_video(tmp_path / "dummy.mp4")
    metrics = track_video(
        video, output_path=tmp_path / "teams.mp4", filter_scenes=False, classify_teams=True
    )
    assert {"team_0_detections", "team_1_detections"} <= metrics.keys()
    # No people in the dummy clip, so nothing can be assigned to a team.
    assert metrics["team_0_detections"] == 0
    assert metrics["team_1_detections"] == 0
    assert metrics["frames_processed"] == 10


@pytest.mark.parametrize(
    "fps, warmup_sec, expected_warmup_frames",
    [
        (25.0, 0.12, 3),
        (25.0, 0.20, 5),
        (10.0, 0.20, 2),  # same seconds at a lower fps = fewer frames
    ],
)
def test_track_video_assigns_teams_after_time_based_warmup(
    tmp_path, monkeypatch, fps, warmup_sec, expected_warmup_frames
):
    """Fake YOLO tracking output: 2 red and 2 blue players on a 6-frame grass clip."""
    import torch
    from ultralytics.engine.results import Results

    h, w, n_frames = 360, 640, 6
    boxes = [(60, 100, 100, 200), (200, 100, 240, 200), (340, 100, 380, 200), (480, 100, 520, 200)]
    kits = [(30, 30, 200), (30, 30, 200), (200, 80, 20), (200, 80, 20)]  # BGR red x2, blue x2

    path = tmp_path / "teams.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for _ in range(n_frames):
        frame = np.full((h, w, 3), (40, 140, 40), dtype=np.uint8)
        for (x1, y1, x2, y2), kit in zip(boxes, kits):
            frame[y1:y2, x1:x2] = kit
        writer.write(frame)
    writer.release()

    class FakeYOLO:
        def __init__(self, *_args, **_kwargs):
            self.predictor = None

        def track(self, frame, **_kwargs):
            data = torch.tensor(
                [[*b, i + 1, 0.9, 0] for i, b in enumerate(boxes)], dtype=torch.float32
            )  # x1, y1, x2, y2, track_id, conf, class
            return [Results(frame, path="", names={0: "person", 32: "sports ball"}, boxes=data)]

    monkeypatch.setattr("ultralytics.YOLO", FakeYOLO)
    from src.team_classifier import TeamClassifier

    fit_sizes = []
    original_fit = TeamClassifier.fit

    def recording_fit(self, colors):
        fit_sizes.append(len(colors))
        return original_fit(self, colors)

    monkeypatch.setattr(TeamClassifier, "fit", recording_fit)

    metrics = track_video(
        path, output_path=tmp_path / "o.mp4", filter_scenes=False, warmup_sec=warmup_sec
    )

    # Fitted once, on 4 players x the warm-up frames worth of jersey colours.
    assert fit_sizes == [4 * expected_warmup_frames]
    # Warm-up frames are back-filled with each track's team, so all 6 frames x 2
    # players per team are labelled.
    assert metrics["team_0_detections"] == 12
    assert metrics["team_1_detections"] == 12
    assert metrics["unique_track_ids"] == 4


def test_default_tracker_config_exists_and_is_football_tuned():
    import yaml

    from src.track import DEFAULT_TRACKER

    cfg = yaml.safe_load(open(DEFAULT_TRACKER))
    assert cfg["tracker_type"] == "botsort"
    assert cfg["track_buffer"] == 60
    assert cfg["track_high_thresh"] == 0.5
    assert cfg["new_track_thresh"] == 0.6
    assert cfg["match_thresh"] == 0.8


@pytest.mark.parametrize(
    "fps, warmup_sec, expected",
    [
        (30.0, 1.5, 45),
        (59.94, 1.5, 90),  # same 1.5 s at 60 fps needs twice the frames
        (25.0, 1.5, 38),  # 37.5 rounds to 38
        (0.0, 1.5, 45),  # missing FPS metadata falls back to 30 fps
        (-1.0, 1.0, 30),
        (30.0, 0.0, 1),  # always at least one frame
    ],
)
def test_warmup_frame_count_is_time_based(fps, warmup_sec, expected):
    assert warmup_frame_count(fps, warmup_sec) == expected


def test_cli_accepts_warmup_sec(tmp_path):
    video = _make_dummy_video(tmp_path / "dummy.mp4", n_frames=3)
    out = tmp_path / "cli.mp4"
    assert main(["--video", str(video), "--output", str(out), "--warmup-sec", "0.5"]) == 0
    assert out.exists()


# --------------------------------------------------------------- phase 4

NEW_METRIC_KEYS = {
    "ball_raw_frames",
    "ball_interpolated_frames",
    "team_0_possession_pct",
    "team_1_possession_pct",
    "passes_count",
    "turnovers_count",
    "telemetry_json_path",
    "telemetry_csv_path",
}
CSV_HEADER = [
    "frame_idx", "time_sec", "is_wide_play", "ball_x", "ball_y",
    "ball_interpolated", "carrier_id", "possession_team",
]


def test_track_video_writes_telemetry_and_handles_no_ball(tmp_path):
    # The dummy clip has no people and no ball.
    video = _make_dummy_video(tmp_path / "dummy.mp4")
    metrics = track_video(video, output_path=tmp_path / "out" / "dummy_tracked.mp4", filter_scenes=False)

    assert (EXPECTED_KEYS | NEW_METRIC_KEYS) <= metrics.keys()
    assert metrics["ball_raw_frames"] == 0
    assert metrics["ball_interpolated_frames"] == 0
    assert metrics["team_0_possession_pct"] == metrics["team_1_possession_pct"] == 0.0
    assert metrics["passes_count"] == metrics["turnovers_count"] == 0

    json_path = tmp_path / "out" / "dummy_telemetry.json"
    csv_path = tmp_path / "out" / "dummy_telemetry.csv"
    assert metrics["telemetry_json_path"] == str(json_path)
    assert metrics["telemetry_csv_path"] == str(csv_path)

    payload = json.loads(json_path.read_text())
    assert set(payload) == {"metrics", "possession", "team_colors_bgr", "events"}
    assert payload["metrics"]["frames_processed"] == 10
    assert payload["events"] == []

    with csv_path.open() as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == CSV_HEADER
    assert len(rows) == 1 + 10
    assert [r[0] for r in rows[1:]] == [str(i) for i in range(10)]
    assert all(r[3] == "" and r[7] == "" for r in rows[1:])  # no ball, no possession


def test_no_telemetry_skips_files(tmp_path):
    video = _make_dummy_video(tmp_path / "dummy.mp4", n_frames=3)
    metrics = track_video(
        video, output_path=tmp_path / "o.mp4", filter_scenes=False, export_telemetry=False
    )
    assert metrics["telemetry_json_path"] is None and metrics["telemetry_csv_path"] is None
    assert not list(tmp_path.glob("*_telemetry.*"))


def test_cli_no_telemetry_flag(tmp_path):
    video = _make_dummy_video(tmp_path / "dummy.mp4", n_frames=3)
    out = tmp_path / "cli.mp4"
    assert main(["--video", str(video), "--output", str(out), "--no-telemetry"]) == 0
    assert out.exists() and not list(tmp_path.glob("*_telemetry.*"))


def test_track_video_possession_end_to_end(tmp_path, monkeypatch):
    """Fake YOLO: 2 red + 2 blue players; the ball sits at red player #1's feet,
    and is missed on two frames, which are interpolated."""
    import torch
    from ultralytics.engine.results import Results

    h, w, n_frames = 360, 640, 12
    boxes = [(60, 100, 100, 200), (200, 100, 240, 200), (340, 100, 380, 200), (480, 100, 520, 200)]
    kits = [(30, 30, 200), (30, 30, 200), (200, 80, 20), (200, 80, 20)]  # BGR red x2, blue x2
    ball = (85, 192, 95, 202)  # 10 px box at player #1's feet
    missed = {5, 6}

    path = tmp_path / "match.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (w, h))
    for _ in range(n_frames):
        frame = np.full((h, w, 3), (40, 140, 40), dtype=np.uint8)
        for (x1, y1, x2, y2), kit in zip(boxes, kits):
            frame[y1:y2, x1:x2] = kit
        writer.write(frame)
    writer.release()

    class FakeYOLO:
        def __init__(self, *_args, **_kwargs):
            self.predictor = None
            self.calls = 0

        def track(self, frame, **_kwargs):
            rows = [[*b, i + 1, 0.9, 0] for i, b in enumerate(boxes)]
            if self.calls not in missed:
                rows.append([*ball, 99, 0.8, 32])
            self.calls += 1
            data = torch.tensor(rows, dtype=torch.float32)  # x1, y1, x2, y2, id, conf, cls
            return [Results(frame, path="", names={0: "person", 32: "sports ball"}, boxes=data)]

    monkeypatch.setattr("ultralytics.YOLO", FakeYOLO)
    metrics = track_video(path, output_path=tmp_path / "o.mp4", filter_scenes=False, warmup_sec=0.12)

    assert metrics["ball_raw_frames"] == n_frames - len(missed)
    assert metrics["ball_interpolated_frames"] == len(missed)
    # Red kits have the higher LAB A chroma, so red is T1 (T0 is the lower-A team).
    assert metrics["team_1_possession_pct"] == 100.0
    assert metrics["team_0_possession_pct"] == 0.0
    assert metrics["passes_count"] == metrics["turnovers_count"] == 0

    rows = list(csv.DictReader(open(metrics["telemetry_csv_path"])))
    # Carrier confirmed after min_hold_frames (3) consecutive frames: frame index 2.
    assert [r["carrier_id"] for r in rows[:3]] == ["", "", "1"]
    assert {r["possession_team"] for r in rows[2:]} == {"1"}
    assert [r["ball_interpolated"] for r in rows[4:8]] == ["False", "True", "True", "False"]
    assert rows[5]["ball_x"] == "90.0" and rows[5]["ball_y"] == "197.0"
