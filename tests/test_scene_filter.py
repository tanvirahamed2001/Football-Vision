import numpy as np

from src.scene_filter import is_camera_cut, is_wide_play_frame

H, W = 360, 640
PITCH_GREEN_BGR = (40, 140, 40)


def _pitch_frame(ball_x=100, seed=0):
    rng = np.random.default_rng(seed)
    frame = np.full((H, W, 3), PITCH_GREEN_BGR, dtype=np.uint8)
    frame = np.clip(frame.astype(int) + rng.integers(-8, 9, frame.shape), 0, 255).astype(np.uint8)
    frame[150:160, ball_x : ball_x + 10] = 255  # small white "ball"
    return frame


def _crowd_frame():
    """Busy, non-pitch image (crowd/stands): varied colours with little green."""
    rng = np.random.default_rng(42)
    frame = rng.integers(0, 256, (H, W, 3), dtype=np.uint8)
    frame[..., 1] = frame[..., 1] // 4  # keep the green channel low
    return frame


def _small_boxes(n=6, height=40):
    return np.array([[50 + i * 90, 150, 70 + i * 90, 150 + height] for i in range(n)])


def test_camera_cut_false_for_similar_frames():
    assert not is_camera_cut(_pitch_frame(100, seed=0), _pitch_frame(110, seed=1))


def test_camera_cut_true_for_scene_change():
    studio = np.full((H, W, 3), (160, 60, 20), dtype=np.uint8)  # blue studio backdrop
    assert is_camera_cut(_pitch_frame(), studio)
    assert is_camera_cut(_pitch_frame(), _crowd_frame())


def test_camera_cut_false_without_previous_frame():
    assert not is_camera_cut(None, _pitch_frame())


def test_wide_play_true_for_green_pitch_with_small_players():
    assert is_wide_play_frame(_pitch_frame(), _small_boxes(6))


def test_wide_play_false_for_non_green_frame():
    assert not is_wide_play_frame(_crowd_frame(), _small_boxes(6))


def test_wide_play_false_for_close_up_boxes():
    huge = np.array([[100, 20, 300, 350], [350, 10, 600, 355]])
    assert not is_wide_play_frame(_pitch_frame(), huge)
    assert not is_wide_play_frame(_pitch_frame(), huge[:1])


def test_wide_play_false_for_too_few_players():
    assert not is_wide_play_frame(_pitch_frame(), _small_boxes(2))


def test_wide_play_false_when_median_box_too_tall():
    # 6 players but most boxes span >45% of frame height (close-up group shot)
    tall = _small_boxes(6, height=int(0.6 * H))
    assert not is_wide_play_frame(_pitch_frame(), tall)


def test_wide_play_accepts_empty_boxes():
    assert not is_wide_play_frame(_pitch_frame(), np.empty((0, 4)))
