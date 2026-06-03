"""
将 TensorBoard 标量曲线按类别导出为 PNG，保存到独立目录。

默认读取 tensorboard_ppo/merged_global（先运行 merge_tensorboard_laptop_runs.py 生成）。

用法:
    python scripts/export_tensorboard_plots.py
    python scripts/export_tensorboard_plots.py --logdir tensorboard_ppo/merged_global --outdir tensorboard_export
    python scripts/export_tensorboard_plots.py --smooth-only
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path(__file__).resolve().parents[1]


def load_event_dir(logdir: Path) -> EventAccumulator:
    event_files = sorted(logdir.glob("events.out.tfevents.*"))
    if not event_files:
        raise FileNotFoundError(f"No event files under: {logdir}")
    # 合并日志通常只有一个 events 文件；若有多个则读目录
    ea = EventAccumulator(str(logdir), size_guidance={"scalars": 0})
    ea.Reload()
    return ea


def tag_category(tag: str) -> str:
    """metrics/xxx -> metrics; train/xxx -> train; 其余 -> other"""
    if "/" in tag:
        return tag.split("/", 1)[0]
    return "other"


def safe_filename(tag: str) -> str:
    return re.sub(r"[^\w\-.]+", "_", tag.replace("/", "__"))


def export_plots(
    logdir: Path,
    outdir: Path,
    smooth_only: bool,
    dpi: int,
) -> None:
    ea = load_event_dir(logdir)
    tags = sorted(ea.Tags().get("scalars", []))
    if smooth_only:
        tags = [t for t in tags if t.endswith("_smooth")]
    if not tags:
        raise RuntimeError("No scalar tags to export.")

    outdir.mkdir(parents=True, exist_ok=True)
    index_lines = [
        "# TensorBoard 曲线导出",
        "",
        f"- 来源: `{logdir}`",
        f"- 输出: `{outdir}`",
        "",
        "## 目录说明",
        "",
        "| 文件夹 | 含义 |",
        "|--------|------|",
        "| `metrics/` | 按 episode 记录的得分、均线、方差等 |",
        "| `train/` | 按 PPO update 记录的损失、熵、ratio 等 |",
        "| `other/` | 其它标量（如 step_rewards） |",
        "",
        "## 文件列表",
        "",
    ]

    for tag in tags:
        events = ea.Scalars(tag)
        if not events:
            continue

        steps = [e.step for e in events]
        values = [e.value for e in events]
        cat = tag_category(tag)
        cat_dir = outdir / cat
        cat_dir.mkdir(parents=True, exist_ok=True)

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(steps, values, linewidth=1.2)
        ax.set_title(tag)
        ax.set_xlabel("step (episode 或 update，见标签)")
        ax.set_ylabel("value")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()

        fname = safe_filename(tag) + ".png"
        out_path = cat_dir / fname
        fig.savefig(out_path, dpi=dpi)
        plt.close(fig)

        rel = f"{cat}/{fname}"
        index_lines.append(f"- `{rel}` — {tag}  (n={len(events)}, step {steps[0]}–{steps[-1]})")
        print(f"  saved {rel}")

    (outdir / "README.md").write_text("\n".join(index_lines) + "\n", encoding="utf-8")
    print(f"\nDone. {len(tags)} plots -> {outdir.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export TensorBoard scalars to categorized PNGs.")
    parser.add_argument(
        "--logdir",
        type=str,
        default="tensorboard_ppo/merged_global",
        help="TensorBoard log directory (default: merged_global).",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default="tensorboard_export",
        help="Output root folder for categorized PNGs.",
    )
    parser.add_argument(
        "--smooth-only",
        action="store_true",
        help="Only export tags ending with _smooth.",
    )
    parser.add_argument("--dpi", type=int, default=150)
    args = parser.parse_args()

    logdir = ROOT / args.logdir
    outdir = ROOT / args.outdir
    if not logdir.is_dir():
        raise SystemExit(f"logdir not found: {logdir}\nRun: python scripts/merge_tensorboard_laptop_runs.py")

    print(f"Reading: {logdir}")
    print(f"Exporting to: {outdir}")
    export_plots(logdir, outdir, args.smooth_only, args.dpi)


if __name__ == "__main__":
    main()
