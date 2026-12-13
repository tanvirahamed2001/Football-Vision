import cv2
import numpy as np
import pytest

from src.detect import detect_video, get_device, main

EXPECTED_KEYS = {
    "device",
    "frames_processed",
    "elapsed_sec",
    "avg_fps",
    "person_detections",
    "ball_detections",
    "frames_with_ball",
}


def _make_dummy_video(path, n_frames=10, width=640, height=360, fps=25.0):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    assert writer.isOpened()
    for i in range(n_frames):
        frame = np.full((height, width, 3), (40, 140, 40), dtype=np.uint8)  # pitch green
        cv2.circle(frame, (50 + i * 50, height // 2), 8, (255, 255, 255), -1)
        writer.write(frame)
    writer.release()
    return path


def test_get_device_returns_mps_or_cpu():
    assert get_device() in {"mps", "cpu"}


def test_detect_video_writes_annotated_output(tmp_path):
    video = _make_dummy_video(tmp_path / "dummy.mp4")
    out = tmp_path / "dummy_detected.mp4"

    metrics = detect_video(video, output_path=out)

    assert EXPECTED_KEYS <= metrics.keys()
    assert metrics["device"] in {"mps", "cpu"}
    assert metrics["frames_processed"] == 10

    assert out.exists()
    cap = cv2.VideoCapture(str(out))
    assert cap.isOpened()
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 10
    assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 640
    assert int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 360
    cap.release()


def test_detect_video_respects_max_frames(tmp_path):
    video = _make_dummy_video(tmp_path / "dummy.mp4")
    metrics = detect_video(video, output_path=tmp_path / "out.mp4", max_frames=3)
    assert metrics["frames_processed"] == 3


def test_missing_video_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        detect_video(tmp_path / "nope.mp4")


def test_cli_exits_cleanly_on_missing_video(tmp_path, capsys):
    assert main(["--video", str(tmp_path / "nope.mp4")]) == 1
    assert "Video not found" in capsys.readouterr().err


def test_cli_exits_cleanly_on_unreadable_video(tmp_path, capsys):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    assert main(["--video", str(bad), "--output", str(tmp_path / "o.mp4")]) == 1
    assert "Error" in capsys.readouterr().err
