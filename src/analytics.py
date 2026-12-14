"""Broadcast-style tactical HUD overlay and LinkedIn demo reel generator."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import deque
from pathlib import Path

import cv2
import numpy as np


def _parse_int(val: str | None) -> int | None:
    if val is None or val.strip() == "":
        return None
    try:
        return int(float(val))
    except ValueError:
        return None


def _parse_float(val: str | None) -> float | None:
    if val is None or val.strip() == "":
        return None
    try:
        return float(val)
    except ValueError:
        return None


def load_telemetry(json_path: Path, csv_path: Path) -> tuple[dict, list[dict]]:
    """Load summary JSON and frame-by-frame CSV telemetry."""
    summary = json.loads(json_path.read_text())
    rows: list[dict] = []
    with csv_path.open(newline="") as f:
        for raw in csv.DictReader(f):
            rows.append(
                {
                    "frame_idx": _parse_int(raw.get("frame_idx")) or 0,
                    "time_sec": _parse_float(raw.get("time_sec")) or 0.0,
                    "is_wide_play": str(raw.get("is_wide_play", "")).lower() == "true",
                    "ball_x": _parse_float(raw.get("ball_x")),
                    "ball_y": _parse_float(raw.get("ball_y")),
                    "ball_interpolated": str(raw.get("ball_interpolated", "")).lower() == "true",
                    "carrier_id": _parse_int(raw.get("carrier_id")),
                    "possession_team": _parse_int(raw.get("possession_team")),
                }
            )
    return summary, rows


def _brighten_bgr(bgr: list[int] | tuple[int, int, int], min_luma: float = 115.0) -> tuple[int, int, int]:
    """Ensure dark jersey colors remain readable on dark HUD panels and pitch radar."""
    b, g, r = [int(c) for c in bgr]
    luma = 0.114 * b + 0.587 * g + 0.299 * r
    if luma >= min_luma:
        return (b, g, r)
    boost = int(min_luma - luma)
    return (min(255, b + boost), min(255, g + boost), min(255, r + boost))


def _blend_rect(
    frame: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int] = (24, 18, 16),
    alpha: float = 0.80,
    border_color: tuple[int, int, int] | None = (95, 75, 130),
) -> None:
    """Draw a semi-transparent dark panel with an optional accent border."""
    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return
    roi = frame[y1:y2, x1:x2]
    overlay = np.full_like(roi, color, dtype=np.uint8)
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0, roi)
    if border_color is not None:
        cv2.rectangle(frame, (x1, y1), (x2 - 1, y2 - 1), border_color, 1, cv2.LINE_AA)


def _draw_pitch_radar(
    frame: np.ndarray,
    ball_norm: tuple[float, float] | None,
    trail: deque[tuple[float, float, int | None]],
    team_colors: tuple[tuple[int, int, int], tuple[int, int, int]],
    approx_speed_kmh: float,
    is_interpolated: bool,
) -> None:
    """Render a 2D tactical pitch minimap with ball trail in the bottom-right corner."""
    h, w = frame.shape[:2]
    pw = max(250, int(w * 0.22))
    ph = int(pw * 0.65)
    margin = 22
    x1 = w - pw - margin
    y1 = h - ph - margin - 26
    x2 = w - margin
    y2 = h - margin

    _blend_rect(frame, x1 - 8, y1 - 28, x2 + 8, y2 + 8, color=(22, 16, 14), alpha=0.84)
    cv2.putText(
        frame,
        "2D PITCH RADAR",
        (x1, y1 - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (215, 200, 245),
        1,
        cv2.LINE_AA,
    )
    speed_label = f"BALL ~{approx_speed_kmh:4.1f} km/h" if ball_norm else "BALL SEARCHING"
    cv2.putText(
        frame,
        speed_label,
        (x2 - 142, y1 - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (165, 235, 200) if ball_norm else (150, 150, 165),
        1,
        cv2.LINE_AA,
    )

    # Pitch turf & FIFA markings
    cv2.rectangle(frame, (x1, y1), (x2, y2), (34, 72, 42), -1)
    line_col = (180, 215, 185)
    cv2.rectangle(frame, (x1, y1), (x2, y2), line_col, 1, cv2.LINE_AA)
    mid_x = (x1 + x2) // 2
    mid_y = (y1 + y2) // 2
    cv2.line(frame, (mid_x, y1), (mid_x, y2), line_col, 1, cv2.LINE_AA)
    cv2.circle(frame, (mid_x, mid_y), int(ph * 0.16), line_col, 1, cv2.LINE_AA)
    cv2.circle(frame, (mid_x, mid_y), 2, line_col, -1, cv2.LINE_AA)

    # Penalty boxes
    box_w = int(pw * 0.15)
    box_h = int(ph * 0.56)
    by1 = mid_y - box_h // 2
    by2 = mid_y + box_h // 2
    cv2.rectangle(frame, (x1, by1), (x1 + box_w, by2), line_col, 1, cv2.LINE_AA)
    cv2.rectangle(frame, (x2 - box_w, by1), (x2, by2), line_col, 1, cv2.LINE_AA)

    # Ball trajectory trail
    pts = list(trail)
    for i in range(1, len(pts)):
        nx0, ny0, _ = pts[i - 1]
        nx1, ny1, t_id = pts[i]
        p0 = (int(x1 + np.clip(nx0, 0.0, 1.0) * pw), int(y1 + np.clip(ny0, 0.0, 1.0) * ph))
        p1 = (int(x1 + np.clip(nx1, 0.0, 1.0) * pw), int(y1 + np.clip(ny1, 0.0, 1.0) * ph))
        col = team_colors[t_id] if t_id in (0, 1) else (90, 225, 255)
        thickness = 1 if i < len(pts) // 2 else 2
        cv2.line(frame, p0, p1, col, thickness, cv2.LINE_AA)

    # Current ball marker
    if ball_norm is not None:
        bx = int(x1 + np.clip(ball_norm[0], 0.0, 1.0) * pw)
        by = int(y1 + np.clip(ball_norm[1], 0.0, 1.0) * ph)
        ring_col = (120, 210, 255) if is_interpolated else (80, 255, 160)
        cv2.circle(frame, (bx, by), 7, ring_col, 1, cv2.LINE_AA)
        cv2.circle(frame, (bx, by), 4, (255, 255, 255), -1, cv2.LINE_AA)


def render_analytics_video(
    video_path: Path,
    json_path: Path,
    csv_path: Path,
    output_path: Path,
) -> dict:
    """Overlay live possession, event toasts, and 2D pitch radar onto tracked video."""
    summary, rows = load_telemetry(json_path, csv_path)
    raw_colors = summary.get("team_colors_bgr", [[90, 95, 100], [100, 105, 185]])
    team_colors = (
        _brighten_bgr(raw_colors[0]),
        _brighten_bgr(raw_colors[1]),
    )
    events = summary.get("events", [])

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open tracked video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Auto-detect whether CSV ball coordinates are normalized [0, 1] or pixel space
    valid_x = [r["ball_x"] for r in rows if r["ball_x"] is not None]
    coords_normalized = bool(valid_x) and max(valid_x) <= 1.5

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    t0_frames = 0
    t1_frames = 0
    passes_so_far = 0
    turnovers_so_far = 0
    event_idx = 0
    active_event: dict | None = None
    event_banner_ttl = int(fps * 1.6)

    trail: deque[tuple[float, float, int | None]] = deque(maxlen=int(fps * 1.8))
    prev_ball_norm: tuple[float, float] | None = None
    ema_speed_kmh = 0.0

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        row = rows[frame_idx] if frame_idx < len(rows) else {}
        poss_team = row.get("possession_team")
        if poss_team == 0:
            t0_frames += 1
        elif poss_team == 1:
            t1_frames += 1

        while event_idx < len(events) and events[event_idx].get("frame", 0) <= frame_idx:
            active_event = events[event_idx]
            if active_event.get("type") == "pass":
                passes_so_far += 1
            elif active_event.get("type") == "turnover":
                turnovers_so_far += 1
            event_idx += 1

        # Ball position normalization & approximate speed
        bx_raw = row.get("ball_x")
        by_raw = row.get("ball_y")
        ball_norm: tuple[float, float] | None = None
        if bx_raw is not None and by_raw is not None:
            nx = bx_raw if coords_normalized else (bx_raw / max(1, width))
            ny = by_raw if coords_normalized else (by_raw / max(1, height))
            ball_norm = (nx, ny)
            trail.append((nx, ny, poss_team))
            if prev_ball_norm is not None:
                dx_m = (nx - prev_ball_norm[0]) * 105.0
                dy_m = (ny - prev_ball_norm[1]) * 68.0
                inst_kmh = math.hypot(dx_m, dy_m) * fps * 3.6
                inst_kmh = min(inst_kmh, 95.0)
                ema_speed_kmh = 0.25 * inst_kmh + 0.75 * ema_speed_kmh
            prev_ball_norm = ball_norm
        else:
            ema_speed_kmh *= 0.90

        # --- Top-Left Broadcast Scoreboard & Possession HUD ---
        hud_x, hud_y, hud_w, hud_h = 22, 22, 410, 128
        _blend_rect(frame, hud_x, hud_y, hud_x + hud_w, hud_y + hud_h, color=(22, 16, 14), alpha=0.84)

        total_poss = max(1, t0_frames + t1_frames)
        p0 = (t0_frames / total_poss) * 100.0
        p1 = 100.0 - p0

        cv2.putText(
            frame,
            "FOOTBALL-VISION  |  1280px TACTICAL TELEMETRY",
            (hud_x + 14, hud_y + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (215, 200, 245),
            1,
            cv2.LINE_AA,
        )

        # Possession bar
        bar_x = hud_x + 14
        bar_y = hud_y + 34
        bar_w = hud_w - 28
        bar_h = 16
        split_w = int(bar_w * (p0 / 100.0))
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + split_w, bar_y + bar_h), team_colors[0], -1)
        cv2.rectangle(frame, (bar_x + split_w, bar_y), (bar_x + bar_w, bar_y + bar_h), team_colors[1], -1)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (210, 210, 220), 1)

        cv2.putText(
            frame,
            f"TEAM 0: {p0:4.1f}%",
            (bar_x, bar_y + 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            team_colors[0],
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"TEAM 1: {p1:4.1f}%",
            (bar_x + bar_w - 135, bar_y + 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            team_colors[1],
            2,
            cv2.LINE_AA,
        )

        # Passes, Turnovers, Carrier status
        carrier = row.get("carrier_id")
        carrier_txt = f"CARRIER #{carrier} (T{poss_team})" if carrier is not None and poss_team in (0, 1) else "CONTESTED"
        cv2.putText(
            frame,
            f"PASSES: {passes_so_far:02d}   TURNOVERS: {turnovers_so_far:02d}",
            (bar_x, bar_y + 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (235, 238, 245),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"BALL: {carrier_txt}",
            (bar_x, bar_y + 82),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (150, 235, 195) if carrier is not None else (175, 180, 195),
            1,
            cv2.LINE_AA,
        )

        # --- Event Callout Toast (Top-Right) ---
        if active_event is not None and (frame_idx - active_event.get("frame", 0)) <= event_banner_ttl:
            ev_type = str(active_event.get("type", "")).upper()
            if ev_type == "PASS":
                msg = f"PASS COMPLETED  |  #{active_event.get('from_id')} -> #{active_event.get('to_id')} (TEAM {active_event.get('to_team')})"
                accent = (110, 240, 175)
            else:
                msg = f"TURNOVER  |  TEAM {active_event.get('from_team')} -> TEAM {active_event.get('to_team')}"
                accent = (115, 145, 255)
            tw = 415
            tx1 = width - tw - 22
            ty1 = 22
            _blend_rect(frame, tx1, ty1, tx1 + tw, ty1 + 42, color=(26, 18, 18), alpha=0.86, border_color=accent)
            cv2.putText(
                frame,
                msg,
                (tx1 + 14, ty1 + 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                accent,
                2,
                cv2.LINE_AA,
            )

        # --- Bottom-Right 2D Pitch Radar ---
        _draw_pitch_radar(
            frame=frame,
            ball_norm=ball_norm,
            trail=trail,
            team_colors=team_colors,
            approx_speed_kmh=ema_speed_kmh,
            is_interpolated=bool(row.get("ball_interpolated", False)),
        )

        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()
    return {
        "frames_rendered": frame_idx,
        "output_path": str(output_path),
        "final_passes": passes_so_far,
        "final_turnovers": turnovers_so_far,
    }


def build_linkedin_demo(
    baseline_video: Path,
    cloud_video: Path,
    analytics_video: Path,
    demo_output: Path,
) -> dict:
    """Create a 33-second LinkedIn showcase reel: split-screen + HUD + summary card."""
    cap_base = cv2.VideoCapture(str(baseline_video))
    cap_cloud = cv2.VideoCapture(str(cloud_video))
    cap_hud = cv2.VideoCapture(str(analytics_video))

    fps = cap_hud.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap_hud.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap_hud.get(cv2.CAP_PROP_FRAME_HEIGHT))

    demo_output.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(demo_output), fourcc, fps, (width, height))

    # Segment 1 (0-8s): Side-by-side Local Baseline vs AWS 1280px Fine-Tuned
    split_frames = int(fps * 8)
    half_w = width // 2
    for _ in range(split_frames):
        ok_b, fb = cap_base.read()
        ok_c, fc = cap_cloud.read()
        if not ok_b or not ok_c:
            break
        left = cv2.resize(fb, (half_w, height))
        right = cv2.resize(fc, (width - half_w, height))
        canvas = np.hstack([left, right])
        cv2.line(canvas, (half_w, 0), (half_w, height), (210, 150, 245), 3)

        _blend_rect(canvas, 18, 18, half_w - 18, 72, alpha=0.85)
        cv2.putText(canvas, "LOCAL BASELINE  |  28.9% BALL COVERAGE", (32, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (180, 185, 200), 2, cv2.LINE_AA)

        _blend_rect(canvas, half_w + 18, 18, width - 18, 72, alpha=0.85)
        cv2.putText(canvas, "AWS T4 1280px YOLO11m  |  96.6% BALL COVERAGE", (half_w + 32, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (130, 245, 190), 2, cv2.LINE_AA)
        writer.write(canvas)

    # Segment 2 (8-28s): Full-screen Tactical Broadcast HUD
    cap_hud.set(cv2.CAP_PROP_POS_FRAMES, split_frames)
    hud_frames = int(fps * 20)
    for _ in range(hud_frames):
        ok_h, fh = cap_hud.read()
        if not ok_h:
            break
        writer.write(fh)

    # Segment 3 (28-33s): Dark-mode Architecture & Benchmark Card
    card = np.full((height, width, 3), (24, 15, 13), dtype=np.uint8)
    _blend_rect(card, 90, 90, width - 90, height - 90, color=(34, 21, 18), alpha=0.95, border_color=(190, 120, 235))
    lines = [
        ("FOOTBALL-VISION", 1.35, (245, 245, 255), 3, 185),
        ("End-to-End Computer Vision & Tactical Match Analytics", 0.72, (195, 155, 245), 2, 235),
        ("Validation mAP50:  0.897  (YOLO11m fine-tuned @ 1280px on AWS EC2 T4)", 0.66, (135, 245, 195), 2, 315),
        ("Raw Ball Detections:  373 -> 1,501 frames  (4.0x gain  |  96.6% total coverage)", 0.66, (235, 238, 245), 1, 365),
        ("Match Telemetry:  44.4% vs 55.6% Possession  |  29 Passes  |  41 Turnovers", 0.66, (235, 238, 245), 1, 415),
        ("Stack:  PyTorch  |  Ultralytics YOLO11  |  BoT-SORT  |  OpenCV  |  Docker  |  AWS S3/EC2", 0.60, (175, 185, 210), 1, 485),
    ]
    for text, scale, col, thick, y_pos in lines:
        cv2.putText(card, text, (140, y_pos), cv2.FONT_HERSHEY_SIMPLEX, scale, col, thick, cv2.LINE_AA)

    for _ in range(int(fps * 5)):
        writer.write(card)

    cap_base.release()
    cap_cloud.release()
    cap_hud.release()
    writer.release()
    return {"demo_output": str(demo_output)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Render tactical HUD and LinkedIn demo video.")
    parser.add_argument("--video", type=Path, default=Path("outputs_cloud/clip_30fps_tracked.mp4"))
    parser.add_argument("--json", type=Path, default=Path("outputs_cloud/clip_30fps_telemetry.json"))
    parser.add_argument("--csv", type=Path, default=Path("outputs_cloud/clip_30fps_telemetry.csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs_cloud/clip_30fps_analytics.mp4"))
    parser.add_argument("--baseline-video", type=Path, default=Path("outputs/clip_30fps_tracked.mp4"))
    parser.add_argument("--demo-output", type=Path, default=Path("outputs_cloud/linkedin_demo.mp4"))
    args = parser.parse_args()

    hud_stats = render_analytics_video(args.video, args.json, args.csv, args.output)
    print(f"Rendered full analytics HUD video: {hud_stats}")

    if args.baseline_video.is_file():
        demo_stats = build_linkedin_demo(args.baseline_video, args.video, args.output, args.demo_output)
        print(f"Rendered 33s LinkedIn showcase reel: {demo_stats}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())