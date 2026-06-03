"""
Merge 7 LAPTOP TensorBoard runs into one log with global step offsets + smoothed curves.

Usage:
    python scripts/merge_tensorboard_laptop_runs.py
    python scripts/merge_tensorboard_laptop_runs.py --smooth 0.95
    tensorboard --logdir tensorboard_ppo/merged_global

In TensorBoard, prefer tags ending with `_smooth` (e.g. metrics/score_smooth).
Raw tags are kept for comparison. Adjust smoothing with --smooth in [0, 1]:
  higher = smoother (0.6 ≈ TensorBoard default slider, 0.95 = very smooth).
"""

from __future__ import annotations

import argparse
import shutil
from collections import defaultdict
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.tensorboard import SummaryWriter

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "tensorboard_ppo"
OUT_DIR = ROOT / "tensorboard_ppo" / "merged_global"

RUN_FILES = [
    "events.out.tfevents.1780044583.LAPTOP-VAEA4TD5.29232.0",
    "events.out.tfevents.1780149333.LAPTOP-VAEA4TD5.13656.0",
    "events.out.tfevents.1780205924.LAPTOP-VAEA4TD5.6344.0",
    "events.out.tfevents.1780236388.LAPTOP-VAEA4TD5.14800.0",
    "events.out.tfevents.1780272043.LAPTOP-VAEA4TD5.1056.0",
    "events.out.tfevents.1780289084.LAPTOP-VAEA4TD5.17036.0",
    "events.out.tfevents.1780399368.LAPTOP-VAEA4TD5.8908.0",
]

EPISODE_TAGS = {
    "metrics/score",
    "metrics/avg_score",
    "metrics/score_std",
    "step_rewards",
}

TRAIN_TAGS = {
    "train/actor_loss",
    "train/critic_loss",
    "train/entropy",
    "train/ratio_mean",
}

# Keep monotonic / diagnostic series unsmoothed
NO_SMOOTH_TAGS = {
    "metrics/best_score",
    "metrics/convergence_speed_episode",
    "metrics/training_time_sec",
}

SMOOTH_TAGS = EPISODE_TAGS | TRAIN_TAGS


def load_run(path: Path) -> EventAccumulator:
    ea = EventAccumulator(str(path), size_guidance={"scalars": 0})
    ea.Reload()
    return ea


def ema_smooth(values: list[float], weight: float) -> list[float]:
    """Exponential moving average (same family as TensorBoard smoothing slider)."""
    if not values:
        return []
    alpha = max(0.0, min(1.0, weight))
    out = [values[0]]
    for v in values[1:]:
        out.append(alpha * out[-1] + (1.0 - alpha) * v)
    return out


def collect_series() -> tuple[dict[str, list[tuple[int, float]]], list[dict]]:
    """Read all runs; return tag -> [(step, value), ...] sorted by step."""
    series: dict[str, list[tuple[int, float]]] = defaultdict(list)
    global_best = float("-inf")
    episode_offset = 0
    update_offset = 0
    segment_meta = []

    for idx, filename in enumerate(RUN_FILES, start=1):
        path = SRC_DIR / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing run file: {path}")

        ea = load_run(path)
        tags = set(ea.Tags().get("scalars", []))
        max_episode_step = 0
        max_update_step = 0

        for tag in sorted(tags):
            events = ea.Scalars(tag)
            if not events:
                continue

            for ev in events:
                if tag in EPISODE_TAGS:
                    step = episode_offset + ev.step
                    value = ev.value
                    max_episode_step = max(max_episode_step, ev.step)
                elif tag in TRAIN_TAGS:
                    step = update_offset + ev.step
                    value = ev.value
                    max_update_step = max(max_update_step, ev.step)
                elif tag == "metrics/best_score":
                    step = episode_offset + ev.step
                    global_best = max(global_best, ev.value)
                    value = global_best
                    max_episode_step = max(max_episode_step, ev.step)
                elif tag == "metrics/convergence_speed_episode":
                    step = episode_offset + ev.step
                    value = episode_offset + ev.value
                    max_episode_step = max(max_episode_step, ev.step)
                elif tag == "metrics/training_time_sec":
                    step = episode_offset + ev.step
                    value = ev.value
                    max_episode_step = max(max_episode_step, ev.step)
                else:
                    continue

                series[tag].append((step, value))

        segment_meta.append(
            {
                "segment": idx,
                "file": filename,
                "episode_range": (episode_offset + 1, episode_offset + max_episode_step),
                "episodes": max_episode_step,
                "update_range": (update_offset + 1, update_offset + max_update_step),
                "updates": max_update_step,
            }
        )
        episode_offset += max_episode_step
        update_offset += max_update_step

    for tag in series:
        series[tag].sort(key=lambda x: x[0])

    return series, segment_meta


def write_series(
    writer: SummaryWriter,
    series: dict[str, list[tuple[int, float]]],
    smooth_weight: float,
    write_raw: bool,
    write_smooth: bool,
) -> None:
    for tag, points in sorted(series.items()):
        steps = [p[0] for p in points]
        values = [p[1] for p in points]

        if write_raw:
            for step, value in zip(steps, values):
                writer.add_scalar(tag, value, step)

        if write_smooth and tag in SMOOTH_TAGS:
            smooth_values = ema_smooth(values, smooth_weight)
            smooth_tag = f"{tag}_smooth"
            for step, value in zip(steps, smooth_values):
                writer.add_scalar(smooth_tag, value, step)


def merge_runs(smooth_weight: float = 0.95, write_raw: bool = True) -> None:
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    series, segment_meta = collect_series()
    writer = SummaryWriter(log_dir=str(OUT_DIR))
    write_series(writer, series, smooth_weight, write_raw=write_raw, write_smooth=True)
    writer.close()

    total_episodes = segment_meta[-1]["episode_range"][1] if segment_meta else 0
    total_updates = segment_meta[-1]["update_range"][1] if segment_meta else 0
    _print_summary(segment_meta, total_episodes, total_updates, smooth_weight)


def _print_summary(
    segment_meta: list[dict],
    total_episodes: int,
    total_updates: int,
    smooth_weight: float,
) -> None:
    print("Merged log written to:", OUT_DIR)
    print("View with: tensorboard --logdir tensorboard_ppo/merged_global")
    print(f"Smoothing: EMA weight={smooth_weight} -> tags suffixed with '_smooth'")
    print("  (e.g. metrics/score_smooth, train/actor_loss_smooth)")
    print()
    print("Segments (global episode ranges):")
    for m in segment_meta:
        er = m["episode_range"]
        print(
            f"  [{m['segment']}] {m['file']}\n"
            f"      episodes: global {er[0]}-{er[1]} ({m['episodes']} eps), "
            f"updates: {m['update_range'][0]}-{m['update_range'][1]}"
        )
    print()
    print(f"Total: {total_episodes} episodes, {total_updates} PPO updates")


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge LAPTOP TensorBoard runs with smoothing.")
    parser.add_argument(
        "--smooth",
        type=float,
        default=0.95,
        help="EMA weight in [0,1]; higher = smoother (default 0.95).",
    )
    parser.add_argument(
        "--smooth-only",
        action="store_true",
        help="Only write *_smooth tags (smaller log, cleaner UI).",
    )
    args = parser.parse_args()
    if not 0.0 <= args.smooth <= 1.0:
        raise SystemExit("--smooth must be between 0 and 1")

    merge_runs(
        smooth_weight=args.smooth,
        write_raw=not args.smooth_only,
    )


if __name__ == "__main__":
    main()
