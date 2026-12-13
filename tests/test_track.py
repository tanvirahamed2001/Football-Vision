import cv2
import numpy as np

from src.track import main, track_video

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
