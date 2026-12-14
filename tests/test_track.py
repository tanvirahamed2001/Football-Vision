import csv
import json

import cv2
import numpy as np
import pytest

from src.track import main, resolve_class_ids, track_video, warmup_frame_count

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
    assert cfg["track_high_thresh"] == 0.35
    assert cfg["new_track_thresh"] == 0.4
    assert cfg["match_thresh"] == 0.8
    assert cfg["with_reid"] is True
    assert cfg["model"] == "auto"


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
    # Carrier confirmed after min_hold_frames (5) detected frames: frame index 4.
    # The interpolated frames 5-6 keep the carrier.
    assert [r["carrier_id"] for r in rows[:5]] == ["", "", "", "", "1"]
    assert {r["possession_team"] for r in rows[4:]} == {"1"}
    assert [r["ball_interpolated"] for r in rows[4:8]] == ["False", "True", "True", "False"]
    assert rows[5]["ball_x"] == "90.0" and rows[5]["ball_y"] == "197.0"


# --------------------------------------------------------------- phase 5: custom models


def test_resolve_class_ids_coco_keeps_person_and_sports_ball():
    ids = resolve_class_ids({0: "person", 32: "sports ball"}, "coco")
    assert ids == {"roles": {0: "player"}, "ball": 32}


@pytest.mark.parametrize(
    "names",
    [
        {0: "Ball", 1: "Goalkeeper", 2: "Player", 3: "Referee"},  # Roboflow-style order
        {0: " PLAYER ", 1: "referee", 2: "goalkeeper", 3: "BALL"},
        ["ball", "goalkeeper", "player", "referee"],  # list form
    ],
)
def test_resolve_class_ids_football_reads_names_case_insensitively(names):
    ids = resolve_class_ids(names, "football")
    items = names.items() if isinstance(names, dict) else enumerate(names)
    expected = {str(n).strip().lower(): i for i, n in items}
    assert ids["ball"] == expected["ball"]
    assert ids["roles"] == {
        expected["player"]: "player",
        expected["goalkeeper"]: "goalkeeper",
        expected["referee"]: "referee",
    }


def test_resolve_class_ids_football_without_ball_or_staff_classes():
    assert resolve_class_ids({0: "player"}, "football") == {"roles": {0: "player"}, "ball": None}


def test_resolve_class_ids_football_requires_player_class():
    with pytest.raises(ValueError, match="no 'player' class"):
        resolve_class_ids({0: "person", 32: "sports ball"}, "football")


def test_resolve_class_ids_rejects_unknown_model_type():
    with pytest.raises(ValueError):
        resolve_class_ids({}, "basketball")


def test_track_video_football_model_excludes_referee_and_goalkeeper(tmp_path, monkeypatch):
    import torch
    from ultralytics.engine.results import Results

    from src.team_classifier import TeamClassifier

    names = {0: "Ball", 1: "Goalkeeper", 2: "Player", 3: "Referee"}
    h, w, n_frames = 360, 640, 8
    # (box, BGR kit, class id, track id)
    people = [
        ((60, 100, 100, 200), (30, 30, 200), 2, 1),  # red player
        ((140, 100, 180, 200), (30, 30, 200), 2, 2),  # red player
        ((300, 100, 340, 200), (200, 80, 20), 2, 3),  # blue player
        ((380, 100, 420, 200), (200, 80, 20), 2, 4),  # blue player
        ((460, 100, 500, 200), (230, 200, 40), 3, 5),  # referee in cyan
        ((560, 100, 600, 200), (0, 230, 230), 1, 6),  # goalkeeper in yellow
    ]
    ball = (325, 192, 335, 202)  # at blue player #3's feet

    path = tmp_path / "football.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (w, h))
    for _ in range(n_frames):
        frame = np.full((h, w, 3), (40, 140, 40), dtype=np.uint8)
        for (x1, y1, x2, y2), kit, _, _ in people:
            frame[y1:y2, x1:x2] = kit
        writer.write(frame)
    writer.release()

    track_calls = []

    class FakeFootballYOLO:
        def __init__(self, weights, *_args, **_kwargs):
            self.weights = weights
            self.names = names
            self.predictor = None

        def track(self, frame, **kwargs):
            track_calls.append(kwargs)
            rows = [[*b, tid, 0.9, cid] for b, _, cid, tid in people]
            rows.append([*ball, 99, 0.8, 0])
            data = torch.tensor(rows, dtype=torch.float32)  # x1, y1, x2, y2, id, conf, cls
            return [Results(frame, path="", names=names, boxes=data)]

    fit_sizes = []
    original_fit = TeamClassifier.fit

    def recording_fit(self, colors):
        fit_sizes.append(len(colors))
        return original_fit(self, colors)

    monkeypatch.setattr("ultralytics.YOLO", FakeFootballYOLO)
    monkeypatch.setattr(TeamClassifier, "fit", recording_fit)

    metrics = track_video(
        path,
        output_path=tmp_path / "o.mp4",
        weights="football_best.pt",
        imgsz=1280,
        model_type="football",
        filter_scenes=False,
        warmup_sec=0.12,  # 3 frames at 25 fps
    )

    # Inference got the requested resolution and all four football classes.
    assert {c["imgsz"] for c in track_calls} == {1280}
    assert sorted(track_calls[0]["classes"]) == [0, 1, 2, 3]
    # Only the 4 outfield players are clustered: 4 colours x 3 warm-up frames.
    assert fit_sizes == [4 * 3]
    # Two players per team on all 8 frames; referee/goalkeeper are never on a team.
    assert metrics["team_0_detections"] == metrics["team_1_detections"] == 2 * n_frames
    assert metrics["unique_track_ids"] == 4
    # The ball still feeds the ball tracker; blue (lower A chroma) is T0.
    assert metrics["ball_raw_frames"] == n_frames
    assert metrics["team_0_possession_pct"] == 100.0
    assert (metrics["weights"], metrics["imgsz"], metrics["model_type"]) == (
        "football_best.pt", 1280, "football"
    )
    telemetry = json.loads(open(metrics["telemetry_json_path"]).read())["metrics"]
    assert (telemetry["weights"], telemetry["imgsz"], telemetry["model_type"]) == (
        "football_best.pt", 1280, "football"
    )


def test_cli_parses_model_flags():
    from src.track import _parse_args

    args = _parse_args(
        ["--video", "v.mp4", "--weights", "best.pt", "--imgsz", "1280", "--model-type", "football"]
    )
    assert (args.weights, args.imgsz, args.model_type) == ("best.pt", 1280, "football")
    defaults = _parse_args(["--video", "v.mp4"])
    assert (defaults.weights, defaults.imgsz, defaults.model_type) == ("yolo11n.pt", 1280, "coco")
    assert (defaults.conf, defaults.ball_conf) == (0.25, 0.10)
    assert _parse_args(["--video", "v.mp4", "--ball-conf", "0.05"]).ball_conf == 0.05
    assert _parse_args(["--video", "v.mp4", "--model", "legacy.pt"]).weights == "legacy.pt"
    with pytest.raises(SystemExit):
        _parse_args(["--video", "v.mp4", "--model-type", "rugby"])


def test_device_flag_overrides_get_device(tmp_path, monkeypatch):
    import torch
    from ultralytics.engine.results import Results

    import src.track as track_mod
    from src.track import _parse_args

    assert _parse_args(["--video", "v.mp4"]).device is None
    assert _parse_args(["--video", "v.mp4", "--device", "0"]).device == "0"

    seen = []

    class FakeYOLO:
        def __init__(self, *_args, **_kwargs):
            self.predictor = None

        def track(self, frame, **kwargs):
            seen.append(kwargs["device"])
            return [Results(frame, path="", names={0: "person"}, boxes=torch.zeros((0, 7)))]

    monkeypatch.setattr("ultralytics.YOLO", FakeYOLO)
    monkeypatch.setattr(track_mod, "get_device", lambda: "auto-picked")
    video = _make_dummy_video(tmp_path / "dummy.mp4", n_frames=2)

    metrics = track_video(video, output_path=tmp_path / "a.mp4", filter_scenes=False, device="cuda:0")
    assert metrics["device"] == "cuda:0" and set(seen) == {"cuda:0"}

    seen.clear()
    metrics = track_video(video, output_path=tmp_path / "b.mp4", filter_scenes=False)
    assert metrics["device"] == "auto-picked" and set(seen) == {"auto-picked"}


# ------------------------------------------------------- tracking accuracy fixes


def _grass_video(path, n_frames, h=360, w=640, fps=25.0):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for _ in range(n_frames):
        writer.write(np.full((h, w, 3), (40, 140, 40), dtype=np.uint8))
    writer.release()
    return path


@pytest.mark.parametrize("use_raw_callback", [True, False])
def test_person_and_ball_confidence_split(tmp_path, monkeypatch, use_raw_callback):
    """Detection runs at min(conf, ball_conf); a 0.15 person is dropped but a
    0.15 ball is kept, and a 0.05 ball (below ball_conf) is ignored."""
    import torch
    from types import SimpleNamespace

    from ultralytics.engine.results import Results

    names = {0: "person", 32: "sports ball"}
    strong, weak = (60, 100, 100, 200), (200, 100, 240, 200)
    good_ball, faint_ball = (300, 190, 310, 200), (500, 190, 510, 200)
    seen_conf = []

    class FakeYOLO:
        def __init__(self, *_args, **_kwargs):
            self.predictor = None
            self.callbacks = []

        def track(self, frame, **kwargs):
            seen_conf.append(kwargs["conf"])
            raw = torch.tensor(
                [[*strong, 0.9, 0], [*weak, 0.15, 0], [*good_ball, 0.15, 32], [*faint_ball, 0.05, 32]],
                dtype=torch.float32,
            )
            for cb in self.callbacks:
                cb(SimpleNamespace(results=[Results(frame, path="", names=names, boxes=raw)]))
            tracked = torch.tensor(
                [[*strong, 1, 0.9, 0], [*weak, 2, 0.15, 0], [*good_ball, 3, 0.15, 32],
                 [*faint_ball, 4, 0.05, 32]],
                dtype=torch.float32,
            )
            return [Results(frame, path="", names=names, boxes=tracked)]

    if use_raw_callback:
        FakeYOLO.add_callback = lambda self, _event, fn: self.callbacks.append(fn)

    monkeypatch.setattr("ultralytics.YOLO", FakeYOLO)
    video = _grass_video(tmp_path / "v.mp4", n_frames=3)
    records = []
    metrics = track_video(
        video, output_path=tmp_path / "o.mp4", filter_scenes=False, classify_teams=False,
        conf=0.25, ball_conf=0.10, export_telemetry=False, records_out=records,
    )
    assert set(seen_conf) == {0.10}
    assert metrics["conf"] == 0.25 and metrics["ball_conf"] == 0.10
    for rec in records:
        assert [p["track_id"] for p in rec["players"]] == [1]  # weak person dropped
        assert rec["ball_raw"] == (305.0, 195.0)  # 0.15 ball kept, 0.05 ball ignored


def test_ball_trail_does_not_bridge_long_gaps():
    from collections import deque

    from src.track import _ball_trail_segments

    trail = deque([(0.0, 0.0), (1.0, 0.0), None, None, None, (9.0, 0.0), (10.0, 0.0)])
    # Gap of 4 frames between (1, 0) and (9, 0).
    assert _ball_trail_segments(trail, max_gap_frames=4) == [
        ((0.0, 0.0), (1.0, 0.0)), ((1.0, 0.0), (9.0, 0.0)), ((9.0, 0.0), (10.0, 0.0)),
    ]
    assert _ball_trail_segments(trail, max_gap_frames=3) == [
        ((0.0, 0.0), (1.0, 0.0)), ((9.0, 0.0), (10.0, 0.0)),
    ]


def test_coco_outlier_kit_track_is_other_without_team(tmp_path, monkeypatch):
    """9 red + 9 blue outfielders and 1 white keeper: the keeper's track gets
    role "other", no team, and is never the ball carrier."""
    import torch
    from ultralytics.engine.results import Results

    h, w, n_frames = 360, 640, 8
    kits = [(30, 30, 200)] * 9 + [(200, 80, 20)] * 9 + [(235, 235, 235)]
    # Outfielders 30 px apart; the keeper 72 px from the nearest one, beyond the
    # 0.6 x 100 px control radius, so only the keeper could own the ball.
    boxes = [(10 + 30 * i, 100, 36 + 30 * i, 200) for i in range(18)] + [(590, 100, 620, 200)]
    keeper_id = len(kits)
    kx1, _, kx2, ky2 = boxes[-1]
    ball = ((kx1 + kx2) / 2 - 4, ky2 - 8, (kx1 + kx2) / 2 + 4, ky2)  # at the keeper's feet

    path = tmp_path / "keeper.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (w, h))
    for _ in range(n_frames):
        frame = np.full((h, w, 3), (40, 140, 40), dtype=np.uint8)
        for (x1, y1, x2, y2), kit in zip(boxes, kits):
            frame[y1:y2, x1 + 3:x2 - 3] = kit
        writer.write(frame)
    writer.release()

    class FakeYOLO:
        def __init__(self, *_args, **_kwargs):
            self.predictor = None

        def track(self, frame, **_kwargs):
            rows = [[*b, i + 1, 0.9, 0] for i, b in enumerate(boxes)] + [[*ball, 99, 0.8, 32]]
            data = torch.tensor(rows, dtype=torch.float32)
            return [Results(frame, path="", names={0: "person", 32: "sports ball"}, boxes=data)]

    monkeypatch.setattr("ultralytics.YOLO", FakeYOLO)
    records = []
    metrics = track_video(
        path, output_path=tmp_path / "o.mp4", filter_scenes=False, warmup_sec=0.08,
        records_out=records,
    )
    keeper = [p for r in records for p in r["players"] if p["track_id"] == keeper_id]
    assert keeper and all(p["role"] == "other" and p["team_id"] is None for p in keeper)
    outfield = [p for r in records for p in r["players"] if p["track_id"] != keeper_id]
    assert all(p["role"] == "player" and p["team_id"] is not None for p in outfield)
    assert metrics["team_0_detections"] + metrics["team_1_detections"] == len(outfield)
    assert metrics["team_0_possession_pct"] == metrics["team_1_possession_pct"] == 0.0
    rows = list(csv.DictReader(open(metrics["telemetry_csv_path"])))
    assert {r["carrier_id"] for r in rows} == {""}
