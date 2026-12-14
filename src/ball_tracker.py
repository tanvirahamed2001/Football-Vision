"""Ball trajectory clean-up and team possession / pass / turnover detection."""

from __future__ import annotations

import math
from typing import Any

Point = tuple[float, float]


def _dist(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def filter_ball_outliers(
    positions: list[Point | None], max_jump_px: float = 250.0
) -> list[Point | None]:
    """Drop isolated detections that teleport away from the ball's confirmed path.

    A detection farther than `max_jump_px * gap` from the last confirmed position
    (`gap` = frames between them) is dropped unless the next detection agrees with
    it, i.e. the ball genuinely moved there. Corroboration also lets the filter
    recover if the very first detection was itself a false positive.
    """
    out = list(positions)
    detected = [i for i, p in enumerate(positions) if p is not None]
    last: tuple[int, Point] | None = None

    for k, i in enumerate(detected):
        p = positions[i]
        if last is None or _dist(p, last[1]) <= max_jump_px * (i - last[0]):
            last = (i, p)
            continue
        nxt = detected[k + 1] if k + 1 < len(detected) else None
        corroborated = (
            nxt is not None
            and _dist(positions[nxt], p) <= max_jump_px * (nxt - i)
            and _dist(positions[nxt], last[1]) > max_jump_px * (nxt - last[0])
        )
        if corroborated:
            last = (i, p)
        else:
            out[i] = None
    return out


def interpolate_ball_positions(
    positions: list[Point | None], max_gap_frames: int = 30
) -> list[tuple[Point | None, bool]]:
    """Linearly fill gaps of at most `max_gap_frames` missing frames between two
    detections. Returns `(pos, is_interpolated)` per frame; leading/trailing gaps
    and longer gaps stay `None`."""
    out: list[tuple[Point | None, bool]] = [(p, False) for p in positions]
    detected = [i for i, p in enumerate(positions) if p is not None]
    for a, b in zip(detected, detected[1:]):
        missing = b - a - 1
        if missing == 0 or missing > max_gap_frames:
            continue
        (x0, y0), (x1, y1) = positions[a], positions[b]
        for i in range(a + 1, b):
            t = (i - a) / (b - a)
            out[i] = ((x0 + t * (x1 - x0), y0 + t * (y1 - y0)), True)
    return out


def _pct(part: int, total: int) -> float:
    return round(100.0 * part / total, 1) if total else 0.0


def control_radius(player: dict[str, Any], ratio: float, fallback_px: float) -> float:
    """Ball-control radius for `player`: `ratio` x its box height (so it shrinks for
    players far from the camera), or `fallback_px` when no `box_h` is given."""
    box_h = player.get("box_h")
    return ratio * float(box_h) if box_h else fallback_px


def compute_possession_and_events(
    frames_data: list[dict[str, Any]],
    fps: float = 30.0,
    control_radius_px: float = 75.0,
    min_hold_frames: int = 5,
    control_radius_ratio: float = 0.6,
) -> dict[str, Any]:
    """Derive ball carrier, team possession and pass/turnover events.

    Each `frames_data` entry: `frame_idx`, `is_wide_play`, `ball_pos` ((x, y) or
    None), optional `ball_interpolated`, and `players`: list of
    `{track_id, team_id, foot_pos, box_h?}`. Players without a team are ignored.

    On wide-play frames with a real (not interpolated) ball detection, the nearest
    player within their control radius (`control_radius_ratio * box_h`, or
    `control_radius_px` without `box_h`) of the ball is the candidate carrier; a
    new carrier is confirmed only after holding the ball for `min_hold_frames`
    detected frames, and the event is logged at the confirming frame. Interpolated
    frames keep the current carrier and leave a pending hold as it is (neither
    started, extended nor cleared): an interpolated straight line is a guess and
    must not hand the ball to whoever it passes. Possession stays with the last
    confirmed team while the ball travels between players. Non-play frames count
    for nobody and break a pending hold streak.
    """
    per_frame: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    team_frames = [0, 0]
    carrier_id: int | None = None
    carrier_team: int | None = None
    pending_id: int | None = None
    pending_team: int | None = None
    pending_count = 0

    for fd in frames_data:
        idx = fd["frame_idx"]
        ball = fd.get("ball_pos")
        wide = bool(fd.get("is_wide_play"))
        interpolated = bool(fd.get("ball_interpolated", False))

        candidate = None
        if wide and ball is not None and not interpolated:
            best = None
            for pl in fd.get("players", []):
                if pl.get("team_id") is None:
                    continue
                d = _dist(ball, pl["foot_pos"])
                radius = control_radius(pl, control_radius_ratio, control_radius_px)
                if d <= radius and (best is None or d < best[0]):
                    best = (d, int(pl["track_id"]), int(pl["team_id"]))
            candidate = best

        if wide and ball is not None and interpolated:
            pass  # guessed position: keep the carrier and any pending hold unchanged
        elif not wide or candidate is None:
            pending_id, pending_team, pending_count = None, None, 0
        elif candidate[1] == carrier_id:
            pending_id, pending_team, pending_count = None, None, 0
        else:
            if candidate[1] == pending_id:
                pending_count += 1
            else:
                pending_id, pending_team, pending_count = candidate[1], candidate[2], 1
            if pending_count >= min_hold_frames:
                if carrier_id is not None:
                    time_sec = round(idx / fps, 2) if fps > 0 else 0.0
                    if pending_team == carrier_team:
                        events.append({
                            "type": "pass", "frame": idx, "time_sec": time_sec,
                            "team": pending_team, "from_id": carrier_id, "to_id": pending_id,
                        })
                    else:
                        events.append({
                            "type": "turnover", "frame": idx, "time_sec": time_sec,
                            "from_team": carrier_team, "to_team": pending_team,
                            "from_id": carrier_id, "to_id": pending_id,
                        })
                carrier_id, carrier_team = pending_id, pending_team
                pending_id, pending_team, pending_count = None, None, 0

        possession_team = carrier_team if wide else None
        if possession_team is not None:
            team_frames[possession_team] += 1
        per_frame.append({
            "frame_idx": idx,
            "ball_x": None if ball is None else float(ball[0]),
            "ball_y": None if ball is None else float(ball[1]),
            "ball_interpolated": bool(fd.get("ball_interpolated", False)),
            "carrier_id": carrier_id if wide else None,
            "possession_team": possession_team,
        })

    total = team_frames[0] + team_frames[1]
    return {
        "per_frame": per_frame,
        "team_0_possession_frames": team_frames[0],
        "team_1_possession_frames": team_frames[1],
        "team_0_possession_pct": _pct(team_frames[0], total),
        "team_1_possession_pct": _pct(team_frames[1], total),
        "passes_count": sum(e["type"] == "pass" for e in events),
        "turnovers_count": sum(e["type"] == "turnover" for e in events),
        "events": events,
    }
