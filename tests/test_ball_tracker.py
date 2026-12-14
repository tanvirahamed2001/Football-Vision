import pytest

from src.ball_tracker import (
    compute_possession_and_events,
    filter_ball_outliers,
    interpolate_ball_positions,
)

# ---------------------------------------------------------------- outliers


def test_filter_removes_impossible_jump_and_keeps_smooth_motion():
    smooth = [(100.0 + 20 * i, 300.0) for i in range(6)]
    positions = smooth[:3] + [(1800.0, 50.0)] + smooth[4:]
    out = filter_ball_outliers(positions, max_jump_px=250.0)
    assert out[3] is None
    assert out[:3] == smooth[:3] and out[4:] == smooth[4:]


def test_filter_scales_allowed_jump_with_frame_gap():
    # 600 px over a 3-frame gap is 200 px/frame: plausible for a struck ball.
    positions = [(0.0, 0.0), None, None, (600.0, 0.0), (650.0, 0.0)]
    assert filter_ball_outliers(positions, max_jump_px=250.0) == positions


def test_filter_accepts_relocation_confirmed_by_next_detection():
    # Camera/ball genuinely moved: two consecutive detections agree on the new spot.
    positions = [(100.0, 100.0), (1500.0, 800.0), (1510.0, 805.0), (1520.0, 810.0)]
    assert filter_ball_outliers(positions) == positions


def test_filter_recovers_from_false_first_detection():
    positions = [(1800.0, 50.0), (100.0, 300.0), (110.0, 300.0), (120.0, 300.0)]
    out = filter_ball_outliers(positions)
    assert out[1:] == positions[1:]


# ----------------------------------------------------------- interpolation


def test_interpolate_fills_five_frame_gap_linearly():
    positions = [(0.0, 0.0)] + [None] * 5 + [(60.0, 120.0)]
    out = interpolate_ball_positions(positions, max_gap_frames=30)
    assert out[0] == ((0.0, 0.0), False) and out[-1] == ((60.0, 120.0), False)
    for i in range(1, 6):
        pos, interp = out[i]
        assert interp is True
        assert pos == pytest.approx((10.0 * i, 20.0 * i))


def test_interpolate_leaves_long_gap_and_edges_empty():
    positions = [None, (0.0, 0.0)] + [None] * 31 + [(310.0, 0.0), None]
    out = interpolate_ball_positions(positions, max_gap_frames=30)
    assert out[0] == (None, False)
    assert all(o == (None, False) for o in out[2:33])
    assert out[-1] == (None, False)


def test_interpolate_accepts_gap_exactly_at_limit():
    positions = [(0.0, 0.0)] + [None] * 3 + [(40.0, 0.0)]
    out = interpolate_ball_positions(positions, max_gap_frames=3)
    assert [o[1] for o in out] == [False, True, True, True, False]


# -------------------------------------------------------------- possession

RED_7 = {"track_id": 7, "team_id": 0}
RED_8 = {"track_id": 8, "team_id": 0}
BLUE_9 = {"track_id": 9, "team_id": 1}
FEET = {7: (100.0, 500.0), 8: (500.0, 500.0), 9: (900.0, 500.0)}


def _frame(idx, holder=None, wide=True, ball=None):
    """Ball at `holder`'s feet (or explicit `ball`); all three players present."""
    if ball is None and holder is not None:
        ball = (FEET[holder][0] + 10.0, FEET[holder][1] - 5.0)
    players = [dict(p, foot_pos=FEET[p["track_id"]]) for p in (RED_7, RED_8, BLUE_9)]
    return {"frame_idx": idx, "is_wide_play": wide, "ball_pos": ball, "players": players}


def _sequence(spec):
    """spec: list of (holder_or_None, wide) per frame."""
    return [_frame(i, holder=h, wide=w) for i, (h, w) in enumerate(spec)]


def test_possession_pct_counts_wide_frames_only():
    # Red #7 holds 6 frames, then a 4-frame replay (non-play), then blue #9 holds 4.
    spec = [(7, True)] * 6 + [(9, False)] * 4 + [(9, True)] * 4
    res = compute_possession_and_events(_sequence(spec), fps=30.0, min_hold_frames=3)
    # Red confirmed at frame 2 -> frames 2..5 = 4 frames, plus frames 10-11 while blue's
    # hold is pending = 6. Blue confirmed at frame 12 -> frames 12..13 = 2.
    assert res["team_0_possession_frames"] == 6
    assert res["team_1_possession_frames"] == 2
    assert res["team_0_possession_pct"] == 75.0
    assert res["team_1_possession_pct"] == 25.0
    non_play = [pf for pf in res["per_frame"] if 6 <= pf["frame_idx"] <= 9]
    assert all(pf["possession_team"] is None and pf["carrier_id"] is None for pf in non_play)


def test_single_frame_spike_does_not_change_carrier():
    spec = [(7, True)] * 5 + [(9, True)] + [(7, True)] * 5
    res = compute_possession_and_events(_sequence(spec), min_hold_frames=3)
    assert res["events"] == []
    assert res["team_1_possession_frames"] == 0
    assert {pf["carrier_id"] for pf in res["per_frame"][2:]} == {7}


def test_logs_pass_and_turnover():
    spec = [(7, True)] * 4 + [(None, True)] * 2 + [(8, True)] * 4 + [(9, True)] * 4
    frames = _sequence(spec)
    for f in frames[4:6]:
        f["ball_pos"] = (300.0, 200.0)  # ball in flight, nobody within radius
    res = compute_possession_and_events(frames, fps=30.0, min_hold_frames=3)

    assert res["passes_count"] == 1 and res["turnovers_count"] == 1
    pass_ev, turnover_ev = res["events"]
    assert pass_ev == {
        "type": "pass", "frame": 8, "time_sec": 0.27, "team": 0, "from_id": 7, "to_id": 8,
    }
    assert turnover_ev == {
        "type": "turnover", "frame": 12, "time_sec": 0.4,
        "from_team": 0, "to_team": 1, "from_id": 8, "to_id": 9,
    }
    # Possession stays with red while the ball is in flight.
    assert [pf["possession_team"] for pf in res["per_frame"][4:6]] == [0, 0]


def test_ignores_players_without_team_and_ball_out_of_reach():
    frames = [_frame(i, ball=(2000.0, 2000.0)) for i in range(5)]
    frames += [
        {"frame_idx": 5 + i, "is_wide_play": True, "ball_pos": (100.0, 500.0),
         "players": [{"track_id": 3, "team_id": None, "foot_pos": (100.0, 500.0)}]}
        for i in range(5)
    ]
    res = compute_possession_and_events(frames)
    assert res["team_0_possession_pct"] == res["team_1_possession_pct"] == 0.0
    assert res["events"] == []


def test_per_frame_carries_ball_fields():
    frames = [_frame(0, holder=7)]
    frames[0]["ball_interpolated"] = True
    pf = compute_possession_and_events(frames)["per_frame"][0]
    assert pf["ball_x"] == 110.0 and pf["ball_y"] == 495.0 and pf["ball_interpolated"] is True


def test_empty_input():
    res = compute_possession_and_events([])
    assert res["per_frame"] == [] and res["events"] == []
    assert res["team_0_possession_pct"] == res["team_1_possession_pct"] == 0.0


# ------------------------------------------- real-detection-only, scaled radius


def test_interpolated_ball_past_opponent_does_not_cause_turnover():
    # Red #7 holds; the ball is then missed and interpolated across blue #9's feet
    # for 6 frames before red #7 is seen with it again.
    frames = [_frame(i, holder=7) for i in range(6)]
    for i in range(6, 12):
        f = _frame(i, holder=9)
        f["ball_interpolated"] = True
        frames.append(f)
    frames += [_frame(i, holder=7) for i in range(12, 15)]
    res = compute_possession_and_events(frames, fps=30.0, min_hold_frames=5)
    assert res["events"] == []
    assert res["turnovers_count"] == 0
    assert {pf["carrier_id"] for pf in res["per_frame"][4:]} == {7}
    assert res["team_1_possession_frames"] == 0


def test_same_frames_with_real_detections_do_cause_turnover():
    # Control for the test above: the same path as real detections does hand over.
    frames = [_frame(i, holder=7) for i in range(6)] + [_frame(i, holder=9) for i in range(6, 12)]
    res = compute_possession_and_events(frames, fps=30.0, min_hold_frames=5)
    assert res["turnovers_count"] == 1


def test_interpolated_frames_do_not_extend_pending_hold():
    # Blue #9 has 3 real frames, then 3 interpolated ones: not yet 5 real frames.
    frames = [_frame(i, holder=7) for i in range(5)]
    frames += [_frame(i, holder=9) for i in range(5, 8)]
    for i in range(8, 11):
        f = _frame(i, holder=9)
        f["ball_interpolated"] = True
        frames.append(f)
    res = compute_possession_and_events(frames, min_hold_frames=5)
    assert res["events"] == []
    # Two more real frames complete the 5-frame hold (the pending streak was kept).
    frames += [_frame(i, holder=9) for i in range(11, 13)]
    res = compute_possession_and_events(frames, min_hold_frames=5)
    assert [e["frame"] for e in res["events"]] == [12]


def test_default_min_hold_is_five_frames():
    frames = [_frame(i, holder=7) for i in range(6)]
    per_frame = compute_possession_and_events(frames)["per_frame"]
    assert [pf["carrier_id"] for pf in per_frame] == [None] * 4 + [7, 7]


@pytest.mark.parametrize(
    "box_h, ball_offset, expected_carrier",
    [
        (40.0, 20.0, 5),     # far player, small box: radius 24 px, ball 20 px away
        (40.0, 30.0, None),  # far player: 30 px is out of reach
        (300.0, 150.0, 5),   # close-up player, big box: radius 180 px, ball 150 px away
        (300.0, 200.0, None),
    ],
)
def test_control_radius_scales_with_box_height(box_h, ball_offset, expected_carrier):
    frames = [
        {
            "frame_idx": i, "is_wide_play": True, "ball_pos": (500.0 + ball_offset, 500.0),
            "players": [{"track_id": 5, "team_id": 0, "foot_pos": (500.0, 500.0), "box_h": box_h}],
        }
        for i in range(6)
    ]
    res = compute_possession_and_events(frames, control_radius_ratio=0.6, min_hold_frames=5)
    assert res["per_frame"][-1]["carrier_id"] == expected_carrier


def test_control_radius_falls_back_to_pixels_without_box_height():
    from src.ball_tracker import control_radius

    assert control_radius({"box_h": 100.0}, 0.6, 75.0) == pytest.approx(60.0)
    assert control_radius({}, 0.6, 75.0) == 75.0
    assert control_radius({"box_h": None}, 0.6, 75.0) == 75.0
