import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "measure_tracking", Path(__file__).resolve().parent.parent / "scripts" / "measure_tracking.py"
)
measure_tracking = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(measure_tracking)


def _pl(tid, team, role="player"):
    return {"track_id": tid, "team_id": team, "role": role}


def test_summarize_counts_boxes_ball_ids_and_flips():
    records = [
        {"is_wide_play": True, "ball_raw": (1.0, 1.0), "players": [_pl(1, 0), _pl(2, 1)]},
        {"is_wide_play": True, "ball_raw": None, "players": [_pl(1, 1), _pl(2, 1), _pl(3, None, "other")]},
        {"is_wide_play": True, "ball_raw": (2.0, 2.0), "players": [_pl(1, 1), _pl(2, None)]},
        # Non-play frames are ignored entirely.
        {"is_wide_play": False, "ball_raw": None, "players": [_pl(9, 0)]},
    ]
    s = measure_tracking.summarize(records)
    assert s["wide_play_frames"] == 3
    assert s["avg_player_boxes_per_wide_frame"] == round(7 / 3, 2)
    assert s["ball_raw_detection_pct"] == round(100 * 2 / 3, 1)
    assert s["unique_player_track_ids"] == 3  # tracks 1-3 ("other" counts); 9 is non-play
    assert s["team_flip_tracks"] == 1  # track 1: 0 -> 1; track 2's None is not a flip


def test_summarize_empty():
    s = measure_tracking.summarize([])
    assert s["avg_player_boxes_per_wide_frame"] == 0.0
    assert s["team_flip_tracks"] == 0
