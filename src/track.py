"""BoT-SORT player tracking with shot filtering, team colours, ball possession and telemetry.

Pass 1 runs detection + tracking and records per-frame players and raw ball
positions. The ball path is then cleaned (outlier filter + gap interpolation per
camera shot) and possession / pass / turnover events are derived. Pass 2 re-reads
the video and renders the annotated output from the recorded data.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter, deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import supervision as sv

from src.ball_tracker import (
    compute_possession_and_events,
    filter_ball_outliers,
    interpolate_ball_positions,
)
from src.detect import BALL_CLASS_ID, PERSON_CLASS_ID, get_device
from src.scene_filter import is_camera_cut, is_wide_play_frame
from src.team_classifier import TeamClassifier, extract_jersey_color

DEFAULT_OUTPUT_DIR = Path("outputs")
# Resolved from the repo root so the default works from any working directory.
DEFAULT_TRACKER = str(Path(__file__).resolve().parent.parent / "configs" / "botsort_football.yaml")
TRACE_LENGTH = 30  # frames of trail drawn behind each player
BALL_TRAIL_LENGTH = 12  # frames of trail drawn behind the ball
DEFAULT_WARMUP_SEC = 1.5  # seconds of wide-play jersey colours used to fit the teams
BALL_MAX_GAP_SEC = 0.4  # longest ball gap filled by interpolation / bridged by the trail
DEFAULT_IMGSZ = 1280  # the ball is a few pixels wide at 640 on a 1080p broadcast frame
DEFAULT_CONF = 0.25  # person boxes
DEFAULT_BALL_CONF = 0.10  # the ball is small and blurred, so it gets a lower threshold
FALLBACK_FPS = 30.0  # used when the container has no FPS metadata
# Palette slots used with custom_color_lookup.
TEAM0_SLOT, TEAM1_SLOT, UNASSIGNED_SLOT, OTHER_SLOT = 0, 1, 2, 3
UNASSIGNED_BGR = (200, 200, 200)
OTHER_BGR = (128, 128, 128)  # goalkeeper / referee flagged by colour outliers (COCO mode)
DEFAULT_TEAM_BGR = [(235, 140, 40), (40, 40, 220)]  # used if teams were never fitted
BALL_BGR = (0, 215, 255)
MODEL_TYPES = ("coco", "football")
FOOTBALL_ROLES = ("player", "goalkeeper", "referee")
ROLE_LABEL = {"goalkeeper": "GK", "referee": "REF"}
CSV_COLUMNS = [
    "frame_idx", "time_sec", "is_wide_play", "ball_x", "ball_y",
    "ball_interpolated", "carrier_id", "possession_team",
]


def resolve_class_ids(names: dict[int, str] | list[str] | None, model_type: str) -> dict[str, Any]:
    """Map a detector's classes to pipeline roles.

    Returns `{"roles": {class_id: role}, "ball": class_id | None}` where role is
    "player", "goalkeeper" or "referee". Only "player" boxes are team-clustered.

    - coco: COCO person (0) is a "player" (no goalkeeper/referee distinction) and
      sports ball is 32.
    - football: classes named ball / player / goalkeeper / referee (any case) are
      looked up in `names`; a model without a "player" class is rejected.
    """
    if model_type == "coco":
        return {"roles": {PERSON_CLASS_ID: "player"}, "ball": BALL_CLASS_ID}
    if model_type != "football":
        raise ValueError(f"Unknown model_type {model_type!r}; expected one of {MODEL_TYPES}")

    items = names.items() if isinstance(names, dict) else enumerate(names or [])
    by_name = {str(n).strip().lower(): int(i) for i, n in items}
    roles = {by_name[r]: r for r in FOOTBALL_ROLES if r in by_name}
    if "player" not in roles.values():
        raise ValueError(
            f"Football model has no 'player' class; model classes are {sorted(by_name)}"
        )
    return {"roles": roles, "ball": by_name.get("ball")}


def default_output_path(video_path: str | Path) -> Path:
    return DEFAULT_OUTPUT_DIR / f"{Path(video_path).stem}_tracked.mp4"


def reset_tracker(model) -> None:
    """Clear all tracker state (tracks, Kalman filter, camera motion) after a cut.

    Ultralytics' `reset()` also restarts IDs at 1, which would hand earlier IDs to
    new players. Keep the ID counter running so every ID stays unique in the clip.
    """
    predictor = getattr(model, "predictor", None)
    for tracker in getattr(predictor, "trackers", None) or []:
        ids = getattr(tracker, "_ids", None)
        tracker.reset()
        if ids is not None:
            tracker._ids = ids


def warmup_frame_count(fps: float, warmup_sec: float) -> int:
    """Number of wide-play frames that make up `warmup_sec` seconds at `fps`."""
    if fps <= 0:
        fps = FALLBACK_FPS
    return max(1, int(round(fps * warmup_sec)))


# ------------------------------------------------------------------ drawing


def _draw_non_play_label(frame: np.ndarray) -> np.ndarray:
    out = frame.copy()
    text, font, scale, thickness = "NON-PLAY", cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    x, y, pad = 12, 12, 6
    overlay = out.copy()
    cv2.rectangle(overlay, (x, y), (x + tw + 2 * pad, y + th + 2 * pad), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.4, out, 0.6, 0, dst=out)
    cv2.putText(out, text, (x + pad, y + th + pad), font, scale, (200, 200, 200), thickness, cv2.LINE_AA)
    return out


def _draw_possession_bar(
    frame: np.ndarray, team_frames: list[int], team_bgr: list[tuple[int, int, int]]
) -> None:
    """Semi-transparent live possession bar, top centre, drawn in place."""
    h, w = frame.shape[:2]
    bar_w, bar_h = int(w * 0.30), max(18, int(h * 0.032))
    x0, y0 = (w - bar_w) // 2, max(6, int(h * 0.012))
    total = team_frames[0] + team_frames[1]

    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + bar_w, y0 + bar_h), (30, 30, 30), -1)
    if total:
        split = x0 + int(round(bar_w * team_frames[0] / total))
        cv2.rectangle(overlay, (x0, y0), (split, y0 + bar_h), team_bgr[0], -1)
        cv2.rectangle(overlay, (split, y0), (x0 + bar_w, y0 + bar_h), team_bgr[1], -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, dst=frame)

    if total:
        p0 = 100.0 * team_frames[0] / total
        text = f"T0 {p0:.1f}% | T1 {100.0 - p0:.1f}%"
    else:
        text = "Possession: --"
    font, scale = cv2.FONT_HERSHEY_SIMPLEX, bar_h / 40.0
    (tw, th), _ = cv2.getTextSize(text, font, scale, 1)
    org = (x0 + (bar_w - tw) // 2, y0 + (bar_h + th) // 2)
    cv2.putText(frame, text, org, font, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, text, org, font, scale, (255, 255, 255), 1, cv2.LINE_AA)


def _ball_trail_segments(
    trail: deque, max_gap_frames: int
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Segments between consecutive known ball positions in `trail` (one entry per
    frame, None when the ball is unknown). Points more than `max_gap_frames` frames
    apart are not joined, so the trail never draws a straight line across a gap."""
    pts = [(i, p) for i, p in enumerate(trail) if p is not None]
    return [(a, b) for (i, a), (j, b) in zip(pts, pts[1:]) if j - i <= max_gap_frames]


def _draw_ball(
    frame: np.ndarray,
    trail: deque,
    pos: tuple[float, float] | None,
    interpolated: bool,
    max_gap_frames: int = 12,
) -> None:
    """Ball trail plus marker: filled for a detection, hollow for an interpolated fill."""
    r = max(4, frame.shape[0] // 150)
    for a, b in _ball_trail_segments(trail, max_gap_frames):
        cv2.line(frame, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), BALL_BGR, 2, cv2.LINE_AA)
    if pos is None:
        return
    c = (int(pos[0]), int(pos[1]))
    if interpolated:
        cv2.circle(frame, c, r, BALL_BGR, 2, cv2.LINE_AA)
    else:
        cv2.circle(frame, c, r, BALL_BGR, -1, cv2.LINE_AA)
        cv2.circle(frame, c, r, (0, 0, 0), 1, cv2.LINE_AA)


def _draw_carrier_marker(frame: np.ndarray, xyxy) -> None:
    """Ball-coloured downward triangle above the ball carrier's box."""
    x1, y1, x2, _ = (float(v) for v in xyxy)
    cx, size = (x1 + x2) / 2, max(8, frame.shape[0] // 70)
    tip_y = y1 - size * 2.2  # clear of the ID label
    tri = np.array(
        [[cx - size, tip_y - size * 1.4], [cx + size, tip_y - size * 1.4], [cx, tip_y]], np.int32
    )
    cv2.fillPoly(frame, [tri], BALL_BGR, cv2.LINE_AA)
    cv2.polylines(frame, [tri], True, (0, 0, 0), 2, cv2.LINE_AA)


# ------------------------------------------------------------- ball cleanup


def clean_ball_path(
    records: list[dict[str, Any]], fps: float
) -> tuple[list[tuple[float, float] | None], list[bool], int]:
    """Outlier-filter and interpolate raw ball centres one camera shot at a time,
    so the ball path never bridges a camera cut. Returns positions, interpolated
    flags, and the number of raw detections dropped as outliers."""
    max_gap = max(1, int(round(fps * BALL_MAX_GAP_SEC)))
    positions: list[tuple[float, float] | None] = [None] * len(records)
    interpolated = [False] * len(records)
    dropped = 0

    start = 0
    for end in range(1, len(records) + 1):
        if end < len(records) and not records[end]["cut"]:
            continue
        raw = [r["ball_raw"] for r in records[start:end]]
        kept = filter_ball_outliers(raw)
        dropped += sum(a is not None and b is None for a, b in zip(raw, kept))
        for k, (pos, interp) in enumerate(interpolate_ball_positions(kept, max_gap_frames=max_gap)):
            positions[start + k], interpolated[start + k] = pos, interp
        start = end

    # The ball is only meaningful on wide in-play frames.
    for i, r in enumerate(records):
        if not r["is_wide_play"]:
            positions[i], interpolated[i] = None, False
    return positions, interpolated, dropped


# ----------------------------------------------------------------- telemetry


def write_telemetry(
    json_path: Path,
    csv_path: Path,
    metrics: dict[str, Any],
    possession: dict[str, Any],
    records: list[dict[str, Any]],
    fps: float,
    team_colors_bgr: list[tuple[int, int, int]] | None,
) -> None:
    summary = {k: v for k, v in possession.items() if k not in ("per_frame", "events")}
    payload = {
        "metrics": metrics,
        "possession": summary,
        "team_colors_bgr": team_colors_bgr,
        "events": possession["events"],
    }
    json_path.write_text(json.dumps(payload, indent=2))

    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for rec, pf in zip(records, possession["per_frame"]):
            writer.writerow({
                "frame_idx": pf["frame_idx"],
                "time_sec": round(pf["frame_idx"] / fps, 3),
                "is_wide_play": rec["is_wide_play"],
                "ball_x": "" if pf["ball_x"] is None else round(pf["ball_x"], 1),
                "ball_y": "" if pf["ball_y"] is None else round(pf["ball_y"], 1),
                "ball_interpolated": pf["ball_interpolated"],
                "carrier_id": "" if pf["carrier_id"] is None else pf["carrier_id"],
                "possession_team": "" if pf["possession_team"] is None else pf["possession_team"],
            })


# ---------------------------------------------------------------- pipeline


def track_video(
    video_path: str | Path,
    output_path: str | Path | None = None,
    weights: str = "yolo11n.pt",
    conf: float = DEFAULT_CONF,
    tracker: str = DEFAULT_TRACKER,
    filter_scenes: bool = True,
    max_frames: int | None = None,
    classify_teams: bool = True,
    warmup_sec: float = DEFAULT_WARMUP_SEC,
    export_telemetry: bool = True,
    imgsz: int = DEFAULT_IMGSZ,
    model_type: str = "coco",
    device: str | None = None,
    ball_conf: float = DEFAULT_BALL_CONF,
    records_out: list[dict[str, Any]] | None = None,
) -> dict:
    """Track players and ball, derive possession, write an annotated mp4 and telemetry.

    `model_type="football"` reads ball / player / goalkeeper / referee class IDs
    from the weights' class names; goalkeepers and referees are tracked and drawn
    but never team-clustered or credited with possession.
    Telemetry goes next to the output video as `<stem>_telemetry.json` / `.csv`.
    Detection runs at `min(conf, ball_conf)`; person boxes below `conf` are then
    dropped, so people keep the stricter threshold while the ball gets the lower one.
    Returns measured metrics for the run. If `records_out` is a list, the per-frame
    pass-1 records (players, raw ball, wide-play flag) are appended to it.
    Raises FileNotFoundError if the video is missing, ValueError if it is unreadable.
    """
    from ultralytics import YOLO  # deferred: slow import

    if model_type not in MODEL_TYPES:
        raise ValueError(f"Unknown model_type {model_type!r}; expected one of {MODEL_TYPES}")
    video_path = Path(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        cap.release()
        raise ValueError(f"Video has invalid dimensions: {video_path}")
    if fps <= 0:
        fps = FALLBACK_FPS

    output_path = Path(output_path) if output_path else default_output_path(video_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        cap.release()
        raise ValueError(f"Could not open video writer: {output_path}")

    device = device if device else get_device()
    model = YOLO(weights)
    class_ids = resolve_class_ids(getattr(model, "names", None), model_type)
    roles: dict[int, str] = class_ids["roles"]
    ball_class = class_ids["ball"]
    track_classes = sorted(roles) + ([ball_class] if ball_class is not None else [])
    # The tracker only returns tracked boxes, and the ball rarely clears the
    # new-track threshold. Capture the raw detections first: this callback is
    # registered before track() adds its own, so it runs before the tracker.
    raw_boxes: dict[str, np.ndarray] = {}

    def _capture_raw(predictor) -> None:
        raw_boxes["data"] = predictor.results[0].boxes.data.cpu().numpy()

    if hasattr(model, "add_callback"):
        model.add_callback("on_predict_postprocess_end", _capture_raw)

    team_classifier = TeamClassifier() if classify_teams else None
    warmup_frames = warmup_frame_count(fps, warmup_sec)
    if max_frames:
        warmup_frames = min(warmup_frames, max_frames)
    warmup_colors: list[np.ndarray] = []
    warmup_seen = 0

    records: list[dict[str, Any]] = []
    camera_cuts = 0
    player_track_frames: Counter[int] = Counter()  # track id -> wide-play frames seen
    prev_frame = None

    start = time.perf_counter()
    try:
        # ---- pass 1: detect, track, classify, record
        while max_frames is None or len(records) < max_frames:
            ok, frame = cap.read()
            if not ok:
                break

            cut = bool(filter_scenes and is_camera_cut(prev_frame, frame))
            if cut:
                camera_cuts += 1
                reset_tracker(model)
                if team_classifier is not None:
                    team_classifier.reset_votes()
            prev_frame = frame

            raw_boxes.pop("data", None)
            result = model.track(
                frame,
                persist=True,
                tracker=tracker,
                classes=track_classes,
                conf=min(conf, ball_conf),
                imgsz=imgsz,
                device=device,
                verbose=False,
            )[0]
            detections = sv.Detections.from_ultralytics(result)
            if detections.confidence is not None and len(detections):
                # Inference ran at the lower ball threshold; hold people to `conf`.
                weak_person = np.isin(detections.class_id, list(roles)) & (detections.confidence < conf)
                detections = detections[~weak_person]
            is_person = np.isin(detections.class_id, list(roles))
            person_boxes = detections.xyxy[is_person]
            player_boxes = detections.xyxy[
                np.isin(detections.class_id, [c for c, r in roles.items() if r == "player"])
            ]
            wide = not filter_scenes or is_wide_play_frame(frame, person_boxes)
            record: dict[str, Any] = {
                "frame_idx": len(records), "cut": cut, "is_wide_play": wide,
                "players": [], "ball_raw": None,
            }
            records.append(record)
            if not wide:
                continue

            # Highest-confidence ball box (raw if captured, else whatever was tracked).
            raw = raw_boxes.get("data")
            if ball_class is None:
                ball_xyxy = None
            elif raw is not None and len(raw):
                balls = raw[(raw[:, -1] == ball_class) & (raw[:, 4] >= ball_conf)]
                ball_xyxy = balls[np.argmax(balls[:, 4]), :4] if len(balls) else None
            else:
                is_ball = detections.class_id == ball_class
                if detections.confidence is not None:
                    is_ball &= detections.confidence >= ball_conf
                ball_xyxy = (
                    detections.xyxy[is_ball][np.argmax(detections.confidence[is_ball])]
                    if is_ball.any() else None
                )
            if ball_xyxy is not None:
                record["ball_raw"] = (
                    float((ball_xyxy[0] + ball_xyxy[2]) / 2), float((ball_xyxy[1] + ball_xyxy[3]) / 2)
                )

            if team_classifier is not None and not team_classifier.is_fitted:
                warmup_colors.extend(
                    c for c in (extract_jersey_color(frame, b) for b in player_boxes) if c is not None
                )
                warmup_seen += 1
                if warmup_seen >= warmup_frames:
                    try:
                        team_classifier.fit(warmup_colors)
                    except ValueError:
                        pass  # not enough distinct colours yet; keep collecting

            # Ultralytics returns only confirmed tracks; tracker_id is None when there are none.
            if detections.tracker_id is None:
                continue
            for xyxy, cid, tid in zip(detections.xyxy, detections.class_id, detections.tracker_id):
                role = roles.get(int(cid))
                if role is None:  # the ball
                    continue
                tid = int(tid)
                team = None
                if role == "player":
                    player_track_frames[tid] += 1
                if role == "player" and team_classifier is not None and team_classifier.is_fitted:
                    color = extract_jersey_color(frame, xyxy)
                    team = (
                        team_classifier.assign_track_team(tid, color)
                        if color is not None
                        else team_classifier.team_of(tid)
                    )
                    if team_classifier.role_of(tid) == "other":
                        # Mostly outlier kit colours: keeper / referee, not a team player.
                        team, role = None, "other"
                record["players"].append({
                    "track_id": tid, "team_id": team, "role": role, "xyxy": xyxy.astype(float),
                    "foot_pos": (float((xyxy[0] + xyxy[2]) / 2), float(xyxy[3])),
                    "box_h": float(xyxy[3] - xyxy[1]),
                })
    finally:
        cap.release()

    # ---- analysis
    # A track's final role wins: one that ended up "other" (outlier kit) is "other"
    # on every frame. Tracks seen during warm-up (before the fit) take their later team.
    last_role: dict[int, str] = {}
    last_team: dict[int, int] = {}
    for rec in records:
        for pl in rec["players"]:
            if pl["role"] in ("player", "other"):
                last_role[pl["track_id"]] = pl["role"]
            if pl["team_id"] is not None:
                last_team[pl["track_id"]] = pl["team_id"]
    for rec in records:
        for pl in rec["players"]:
            if last_role.get(pl["track_id"]) == "other":
                pl["role"], pl["team_id"] = "other", None
    team_detections = [0, 0]
    for rec in records:
        for pl in rec["players"]:
            if pl["team_id"] is None and pl["role"] == "player":
                pl["team_id"] = last_team.get(pl["track_id"])
            if pl["team_id"] is not None:
                team_detections[pl["team_id"]] += 1

    ball_pos, ball_interp, ball_dropped = clean_ball_path(records, fps)
    possession = compute_possession_and_events(
        [
            {
                "frame_idx": rec["frame_idx"], "is_wide_play": rec["is_wide_play"],
                "ball_pos": ball_pos[i], "ball_interpolated": ball_interp[i],
                "players": rec["players"],
            }
            for i, rec in enumerate(records)
        ],
        fps=fps,
    )

    fitted = team_classifier is not None and team_classifier.is_fitted
    team_bgr = list(team_classifier.team_colors_bgr) if fitted else list(DEFAULT_TEAM_BGR)

    # ---- pass 2: render
    palette = sv.ColorPalette(
        [sv.Color.from_bgr_tuple(c) for c in team_bgr + [UNASSIGNED_BGR, OTHER_BGR]]
    )
    box_annotator = sv.BoxAnnotator(color=palette)
    label_annotator = sv.LabelAnnotator(color=palette, text_color=sv.Color.BLACK)
    trace_annotator = sv.TraceAnnotator(color=palette, trace_length=TRACE_LENGTH)
    ball_trail: deque = deque(maxlen=BALL_TRAIL_LENGTH)
    trail_max_gap = max(1, int(round(fps * BALL_MAX_GAP_SEC)))
    live_team_frames = [0, 0]

    cap = cv2.VideoCapture(str(video_path))
    try:
        for i, rec in enumerate(records):
            ok, frame = cap.read()
            if not ok:
                break
            pf = possession["per_frame"][i]
            if pf["possession_team"] is not None:
                live_team_frames[pf["possession_team"]] += 1
            if rec["cut"]:
                trace_annotator = sv.TraceAnnotator(color=palette, trace_length=TRACE_LENGTH)
                ball_trail.clear()

            if not rec["is_wide_play"]:
                ball_trail.clear()
                annotated = _draw_non_play_label(frame)
                _draw_possession_bar(annotated, live_team_frames, team_bgr)
                writer.write(annotated)
                continue

            annotated = frame.copy()
            players = rec["players"]
            if players:
                dets = sv.Detections(
                    xyxy=np.array([p["xyxy"] for p in players], dtype=float),
                    class_id=np.full(len(players), PERSON_CLASS_ID),
                    tracker_id=np.array([p["track_id"] for p in players]),
                )
                lookup = np.array(
                    [
                        OTHER_SLOT if p["role"] == "other"
                        else UNASSIGNED_SLOT if p["team_id"] is None
                        else p["team_id"]
                        for p in players
                    ],
                    dtype=np.int64,
                )
                labels = [
                    f"{ROLE_LABEL[p['role']]} #{p['track_id']}" if p["role"] in ROLE_LABEL
                    else f"#{p['track_id']}" if p["team_id"] is None
                    else f"T{p['team_id']} #{p['track_id']}"
                    for p in players
                ]
                annotated = trace_annotator.annotate(annotated, dets, custom_color_lookup=lookup)
                annotated = box_annotator.annotate(annotated, dets, custom_color_lookup=lookup)
                annotated = label_annotator.annotate(
                    annotated, dets, labels=labels, custom_color_lookup=lookup
                )

            ball_trail.append(ball_pos[i])
            _draw_ball(annotated, ball_trail, ball_pos[i], ball_interp[i], trail_max_gap)
            carrier = next((p for p in players if p["track_id"] == pf["carrier_id"]), None)
            if carrier is not None:
                _draw_carrier_marker(annotated, carrier["xyxy"])
            _draw_possession_bar(annotated, live_team_frames, team_bgr)
            writer.write(annotated)
    finally:
        cap.release()
        writer.release()
    elapsed = time.perf_counter() - start

    frames_processed = len(records)
    wide_play_frames = sum(r["is_wide_play"] for r in records)
    lengths = list(player_track_frames.values())
    stem = video_path.stem
    json_path = output_path.parent / f"{stem}_telemetry.json" if export_telemetry else None
    csv_path = output_path.parent / f"{stem}_telemetry.csv" if export_telemetry else None

    metrics = {
        "device": device,
        "weights": str(weights),
        "imgsz": imgsz,
        "conf": conf,
        "ball_conf": ball_conf,
        "model_type": model_type,
        "frames_processed": frames_processed,
        "wide_play_frames": wide_play_frames,
        "non_play_frames": frames_processed - wide_play_frames,
        "camera_cuts": camera_cuts,
        "elapsed_sec": round(elapsed, 3),
        "avg_fps": round(frames_processed / elapsed, 2) if elapsed > 0 else 0.0,
        "unique_track_ids": len(player_track_frames),
        "avg_track_length_frames": round(float(np.mean(lengths)), 2) if lengths else 0.0,
        "team_0_detections": team_detections[0],
        "team_1_detections": team_detections[1],
        "ball_raw_frames": sum(
            p is not None and not interp for p, interp in zip(ball_pos, ball_interp)
        ),
        "ball_interpolated_frames": sum(ball_interp),
        "ball_outliers_dropped": ball_dropped,
        "team_0_possession_pct": possession["team_0_possession_pct"],
        "team_1_possession_pct": possession["team_1_possession_pct"],
        "passes_count": possession["passes_count"],
        "turnovers_count": possession["turnovers_count"],
        "output_path": str(output_path),
        "telemetry_json_path": str(json_path) if json_path else None,
        "telemetry_csv_path": str(csv_path) if csv_path else None,
    }
    if records_out is not None:
        records_out.extend(records)
    if export_telemetry:
        write_telemetry(
            json_path, csv_path, metrics, possession, records, fps,
            team_bgr if fitted else None,
        )
    return metrics


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Track players and ball in a football video.")
    p.add_argument("--video", required=True, help="Path to input video")
    p.add_argument("--output", default=None, help="Output mp4 path")
    p.add_argument(
        "--weights",
        "--model",
        dest="weights",
        default="yolo11n.pt",
        help="YOLO weights: a COCO model or a fine-tuned football detector (.pt)",
    )
    p.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ, help="Inference image size (pixels)")
    p.add_argument(
        "--model-type",
        choices=MODEL_TYPES,
        default="coco",
        help="coco: person=0/ball=32; football: ball/player/goalkeeper/referee by class name",
    )
    p.add_argument(
        "--device",
        default=None,
        help='Override device: "0" / "cuda" for NVIDIA GPUs, "mps", "cpu". '
        "Default: get_device() (mps or cpu; pass --device 0 on a CUDA machine).",
    )
    p.add_argument("--conf", type=float, default=DEFAULT_CONF, help="Person confidence threshold")
    p.add_argument(
        "--ball-conf",
        type=float,
        default=DEFAULT_BALL_CONF,
        help="Ball confidence threshold (detection runs at min(conf, ball-conf))",
    )
    p.add_argument(
        "--tracker",
        default=DEFAULT_TRACKER,
        help="Tracker config (default: configs/botsort_football.yaml; Ultralytics' stock: botsort.yaml)",
    )
    p.add_argument(
        "--no-scene-filter",
        dest="filter_scenes",
        action="store_false",
        help="Track every frame; skip camera-cut and wide-play filtering",
    )
    p.add_argument("--max-frames", type=int, default=None, help="Stop after N frames")
    p.add_argument(
        "--no-team-classify",
        dest="classify_teams",
        action="store_false",
        help="Skip jersey-colour team clustering",
    )
    p.add_argument(
        "--warmup-sec",
        type=float,
        default=DEFAULT_WARMUP_SEC,
        help="Seconds of wide-play footage used to fit the team colours",
    )
    p.add_argument(
        "--no-telemetry",
        dest="export_telemetry",
        action="store_false",
        help="Skip writing <stem>_telemetry.json / .csv",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        metrics = track_video(
            args.video,
            output_path=args.output,
            weights=args.weights,
            conf=args.conf,
            tracker=args.tracker,
            filter_scenes=args.filter_scenes,
            max_frames=args.max_frames,
            classify_teams=args.classify_teams,
            warmup_sec=args.warmup_sec,
            export_telemetry=args.export_telemetry,
            imgsz=args.imgsz,
            model_type=args.model_type,
            device=args.device,
            ball_conf=args.ball_conf,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    for key, value in metrics.items():
        print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
