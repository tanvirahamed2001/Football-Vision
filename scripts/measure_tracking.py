"""Measure tracking quality of src.track on one clip.

Prints, from the pipeline's own pass-1 records:
- avg player boxes per wide-play frame (every tracked person box)
- % of wide-play frames with a raw ball detection (before outlier filter / interpolation)
- unique player track IDs, incl. COCO "other" (ID-churn proxy: fewer is better)
- "player" tracks whose team flips at least once during the clip

Usage:
    python scripts/measure_tracking.py --video data/mbappe_goal1_10s.mp4 \
        --out-metrics outputs/baseline_metrics.txt
Any extra flags (e.g. --imgsz 640) are passed through to src.track.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.track import _parse_args, track_video  # noqa: E402


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Tracking-quality numbers from track_video's per-frame records."""
    wide = [r for r in records if r["is_wide_play"]]
    boxes = sum(len(r["players"]) for r in wide)
    ball = sum(r["ball_raw"] is not None for r in wide)

    team_seq: dict[int, list[int]] = {}
    for r in wide:
        for pl in r["players"]:
            if pl.get("role") == "player" and pl.get("team_id") is not None:
                team_seq.setdefault(pl["track_id"], []).append(pl["team_id"])
    # "other" = COCO person flagged as keeper/referee by kit colour; still counted so
    # the ID-churn number stays comparable before and after that classification.
    player_ids = {
        pl["track_id"] for r in wide for pl in r["players"] if pl.get("role") in ("player", "other")
    }
    flips = sum(any(a != b for a, b in zip(s, s[1:])) for s in team_seq.values())

    return {
        "wide_play_frames": len(wide),
        "avg_player_boxes_per_wide_frame": round(boxes / len(wide), 2) if wide else 0.0,
        "ball_raw_detection_pct": round(100.0 * ball / len(wide), 1) if wide else 0.0,
        "unique_player_track_ids": len(player_ids),
        "team_flip_tracks": flips,
    }


def main(argv: list[str] | None = None) -> int:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--out-metrics", default=None, help="Also write the report to this file")
    pre.add_argument("--label", default="", help="Free-text label written into the report")
    ours, rest = pre.parse_known_args(argv)
    if "--no-telemetry" not in rest:
        rest.append("--no-telemetry")  # don't overwrite <stem>_telemetry.* from real runs
    args = _parse_args(rest)

    records: list[dict[str, Any]] = []
    metrics = track_video(
        args.video, output_path=args.output, weights=args.weights, conf=args.conf,
        tracker=args.tracker, filter_scenes=args.filter_scenes, max_frames=args.max_frames,
        classify_teams=args.classify_teams, warmup_sec=args.warmup_sec,
        export_telemetry=args.export_telemetry, imgsz=args.imgsz, model_type=args.model_type,
        device=args.device, records_out=records,
        ball_conf=args.ball_conf,
    )
    report = {"label": ours.label, "video": args.video, **summarize(records)}
    for k in ("ball_outliers_dropped", "ball_interpolated_frames", "team_0_possession_pct",
              "team_1_possession_pct", "passes_count", "turnovers_count", "weights", "model_type",
              "imgsz", "device", "frames_processed", "avg_fps", "output_path"):
        report[k] = metrics[k]
    text = "\n".join(f"{k}: {v}" for k, v in report.items()) + "\n"
    print(text, end="")
    if ours.out_metrics:
        Path(ours.out_metrics).parent.mkdir(parents=True, exist_ok=True)
        Path(ours.out_metrics).write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
