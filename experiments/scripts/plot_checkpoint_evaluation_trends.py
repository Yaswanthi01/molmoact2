#!/usr/bin/env python3
"""Plot open-loop evaluation trends across training checkpoints."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from plot_training_action_loss import extract_losses, find_log_paths, rolling_mean


STEP_PATTERN = re.compile(r"^step(\d+)$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare aggregate action and binary gripper metrics across checkpoints."
    )
    parser.add_argument(
        "comparison_root",
        type=Path,
        help="Directory containing stepXXXX evaluation directories.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output PDF or PNG (default: COMPARISON_ROOT/checkpoint_trends.pdf).",
    )
    parser.add_argument(
        "--csv-output",
        type=Path,
        default=None,
        help="Output CSV (default: COMPARISON_ROOT/checkpoint_trends.csv).",
    )
    parser.add_argument(
        "--training-log-dir",
        type=Path,
        default=None,
        help=(
            "Optional SLURM log directory. When provided, include the continuous "
            "action-flow training-loss curve in the same figure."
        ),
    )
    parser.add_argument(
        "--training-log-pattern",
        action="append",
        default=None,
        help=(
            "Optional training-log glob. Repeat to include multiple run names. "
            "Defaults to the one-epoch and 50k continuation logs."
        ),
    )
    parser.add_argument(
        "--loss-window",
        type=int,
        default=50,
        help="Rolling-mean window for training loss (default: 50 logged points).",
    )
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise SystemExit(f"Required report not found: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Could not read {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise SystemExit(f"Expected a JSON object in {path}")
    return value


def grouped_mse(
    action_names: list[str], per_dim: list[float], selected: set[str]
) -> float:
    values = [
        value for name, value in zip(action_names, per_dim) if name in selected
    ]
    if not values:
        raise SystemExit(f"Missing action dimensions: {sorted(selected)}")
    return float(np.mean(values))


def load_checkpoint(step_dir: Path, step: int) -> dict[str, Any]:
    aggregate = read_json(step_dir / "full_evaluation_summary.json")
    gripper = read_json(step_dir / "gripper_binary_summary.json")
    metrics = aggregate.get("metrics")
    gripper_metrics = gripper.get("metrics")
    if not isinstance(metrics, dict) or not isinstance(gripper_metrics, dict):
        raise SystemExit(f"Missing metrics in reports under {step_dir}")
    if not aggregate.get("complete") or not gripper.get("complete"):
        raise SystemExit(f"Incomplete evaluation reports under {step_dir}")
    for field in ("checkpoint", "dataset", "norm_tag"):
        if field in gripper and aggregate.get(field) != gripper.get(field):
            raise SystemExit(f"{field} mismatch between reports under {step_dir}")
    aggregate_indices = aggregate.get("evaluated_episode_indices")
    gripper_indices = gripper.get("evaluated_episode_indices")
    if aggregate_indices != gripper_indices:
        raise SystemExit(f"Episode-index mismatch between reports under {step_dir}")
    if int(aggregate.get("total_evaluated_frames", 0)) != int(
        gripper.get("total_frames", 0)
    ):
        raise SystemExit(f"Frame-count mismatch between reports under {step_dir}")
    checkpoint_name = Path(str(aggregate.get("checkpoint", ""))).name
    if checkpoint_name != f"step{step}":
        raise SystemExit(
            f"Checkpoint recorded under {step_dir} is {checkpoint_name!r}, "
            f"expected 'step{step}'"
        )

    action_names = [str(name) for name in aggregate.get("action_names", [])]
    per_dim = [float(value) for value in metrics.get("average_mse_raw_per_dim", [])]
    if not action_names or len(action_names) != len(per_dim):
        raise SystemExit(f"Invalid per-dimension metrics under {step_dir}")

    episode_mse: list[float] = []
    for summary_path in sorted(step_dir.glob("episode*/summary.json")):
        summary = read_json(summary_path)
        value = summary.get("average_mse_raw")
        if value is not None:
            episode_mse.append(float(value))
    if not episode_mse:
        raise SystemExit(f"No per-episode raw MSE values found under {step_dir}")

    return {
        "step": step,
        "checkpoint": aggregate.get("checkpoint"),
        "dataset": aggregate.get("dataset"),
        "norm_tag": aggregate.get("norm_tag"),
        "episode_indices": aggregate_indices,
        "episodes": int(aggregate.get("evaluated_episodes", len(episode_mse))),
        "frames": int(aggregate.get("total_evaluated_frames", 0)),
        "overall_raw_mse": float(metrics["average_mse_raw"]),
        "ee_pose_raw_mse": float(metrics["average_mse_raw_nongripper"]),
        "position_raw_mse": grouped_mse(
            action_names, per_dim, {"ee_x", "ee_y", "ee_z"}
        ),
        "rotation_raw_mse": grouped_mse(
            action_names,
            per_dim,
            {"ee_rot_0", "ee_rot_1", "ee_rot_2", "ee_rot_3"},
        ),
        "gripper_raw_mse": float(metrics["average_mse_raw_gripper"]),
        "gripper_accuracy": gripper_metrics.get("accuracy"),
        "gripper_precision": gripper_metrics.get("precision_positive"),
        "gripper_recall": gripper_metrics.get("recall_positive"),
        "gripper_f1": gripper_metrics.get("f1_positive"),
        "episode_raw_mse": episode_mse,
    }


def finite_metric(records: list[dict[str, Any]], key: str) -> np.ndarray:
    values = []
    for record in records:
        value = record.get(key)
        values.append(np.nan if value is None else float(value))
    return np.asarray(values, dtype=np.float64)


def main() -> None:
    args = parse_args()
    root = args.comparison_root.expanduser().resolve()
    output = (
        args.output.expanduser().resolve()
        if args.output is not None
        else root / "checkpoint_trends.pdf"
    )
    csv_output = (
        args.csv_output.expanduser().resolve()
        if args.csv_output is not None
        else root / "checkpoint_trends.csv"
    )

    step_dirs: list[tuple[int, Path]] = []
    for path in root.iterdir() if root.is_dir() else []:
        match = STEP_PATTERN.fullmatch(path.name)
        if path.is_dir() and match:
            step_dirs.append((int(match.group(1)), path))
    if not step_dirs:
        raise SystemExit(f"No stepXXXX directories found under: {root}")

    records = [
        load_checkpoint(path, step) for step, path in sorted(step_dirs)
    ]
    reference = records[0]
    for record in records[1:]:
        for field in ("dataset", "norm_tag", "episode_indices"):
            if record[field] != reference[field]:
                raise SystemExit(
                    f"Cannot compare step{record['step']}: {field} differs from "
                    f"step{reference['step']}"
                )
    steps = np.asarray([record["step"] for record in records], dtype=np.int64)

    include_training_loss = args.training_log_dir is not None
    figure_rows = 3 if include_training_loss else 2
    figure, axes = plt.subplots(
        figure_rows,
        2,
        figsize=(15, 14 if include_training_loss else 10),
        constrained_layout=True,
    )

    axes[0, 0].plot(
        steps,
        finite_metric(records, "ee_pose_raw_mse"),
        marker="o",
        linewidth=2,
        label="All EE dimensions",
    )
    axes[0, 0].plot(
        steps,
        finite_metric(records, "position_raw_mse"),
        marker="o",
        linewidth=2,
        label="EE position",
    )
    axes[0, 0].plot(
        steps,
        finite_metric(records, "rotation_raw_mse"),
        marker="o",
        linewidth=2,
        label="EE rotation components",
    )
    axes[0, 0].set_title("Continuous end-effector error")
    axes[0, 0].set_ylabel("Raw MSE (lower is better)")
    axes[0, 0].legend(frameon=False)

    for key, label in (
        ("gripper_accuracy", "Accuracy"),
        ("gripper_f1", "F1"),
        ("gripper_precision", "Precision"),
        ("gripper_recall", "Recall"),
    ):
        axes[0, 1].plot(
            steps,
            finite_metric(records, key),
            marker="o",
            linewidth=2,
            label=label,
        )
    axes[0, 1].set_title("Binary gripper performance")
    axes[0, 1].set_ylabel("Score (higher is better)")
    axes[0, 1].set_ylim(0.0, 1.02)
    axes[0, 1].legend(frameon=False)

    axes[1, 0].plot(
        steps,
        finite_metric(records, "overall_raw_mse"),
        marker="o",
        linewidth=2,
        label="Overall action",
    )
    axes[1, 0].plot(
        steps,
        finite_metric(records, "gripper_raw_mse"),
        marker="o",
        linewidth=2,
        label="Gripper",
    )
    axes[1, 0].set_title("Overall and gripper regression error")
    axes[1, 0].set_ylabel("Raw MSE (lower is better)")
    axes[1, 0].legend(frameon=False)

    axes[1, 1].boxplot(
        [record["episode_raw_mse"] for record in records],
        labels=[str(step) for step in steps],
        showfliers=True,
    )
    axes[1, 1].set_title("Per-episode overall raw MSE")
    axes[1, 1].set_ylabel("Raw MSE (lower is better)")
    axes[1, 1].tick_params(axis="x", rotation=45)

    checkpoint_axes = axes[:2, :].flat
    for axis in checkpoint_axes:
        axis.grid(alpha=0.25)
        axis.set_xlabel("Optimizer checkpoint step")

    if include_training_loss:
        log_dir = args.training_log_dir.expanduser().resolve()
        log_paths = find_log_paths(log_dir, args.training_log_pattern)
        if not log_paths:
            raise SystemExit(f"No matching training logs found under: {log_dir}")
        loss_steps, losses = extract_losses(log_paths)
        smoothed_loss, loss_window = rolling_mean(losses, args.loss_window)
        smoothed_steps = loss_steps[loss_window - 1 :]

        loss_axis = axes[2, 0]
        loss_axis.plot(
            loss_steps,
            losses,
            color="#8fb9dd",
            alpha=0.4,
            linewidth=0.8,
            label="Logged action-flow loss",
        )
        loss_axis.plot(
            smoothed_steps,
            smoothed_loss,
            color="#174a7e",
            linewidth=2.0,
            label=f"Rolling mean ({loss_window} logged points)",
        )
        for step in steps:
            loss_axis.axvline(
                int(step), color="#777777", alpha=0.18, linewidth=0.8
            )
        loss_axis.set_title("Continuous action-expert training loss")
        loss_axis.set_xlabel("Optimizer step")
        loss_axis.set_ylabel("train/action_flow_loss")
        loss_axis.grid(alpha=0.25)
        loss_axis.legend(frameon=False)

        axes[2, 1].axis("off")
        axes[2, 1].text(
            0.0,
            1.0,
            "How to select a checkpoint\n\n"
            "• Lower EE MSE is better.\n"
            "• Higher gripper F1/accuracy is better.\n"
            "• Prefer stable performance across episodes.\n"
            "• A falling training loss alone does not prove better rollout performance.\n"
            "• Confirm the final choice with closed-loop evaluation.",
            va="top",
            fontsize=11,
            linespacing=1.5,
        )

    figure.suptitle(
        "MolmoAct2 Panda milestone open-loop evaluation trends", fontsize=15
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(figure)

    csv_fields = [
        "step",
        "episodes",
        "frames",
        "overall_raw_mse",
        "ee_pose_raw_mse",
        "position_raw_mse",
        "rotation_raw_mse",
        "gripper_raw_mse",
        "gripper_accuracy",
        "gripper_precision",
        "gripper_recall",
        "gripper_f1",
    ]
    csv_output.parent.mkdir(parents=True, exist_ok=True)
    with csv_output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=csv_fields)
        writer.writeheader()
        for record in records:
            writer.writerow({key: record.get(key) for key in csv_fields})

    best_ee = min(records, key=lambda record: record["ee_pose_raw_mse"])
    valid_f1 = [
        record for record in records if record.get("gripper_f1") is not None
    ]
    best_f1 = (
        None
        if not valid_f1
        else max(valid_f1, key=lambda record: float(record["gripper_f1"]))
    )

    print(f"Checkpoints plotted: {len(records)}")
    print(
        f"Lowest EE-pose MSE: step{best_ee['step']} "
        f"({best_ee['ee_pose_raw_mse']})"
    )
    if best_f1 is not None:
        print(
            f"Highest gripper F1: step{best_f1['step']} "
            f"({best_f1['gripper_f1']})"
        )
    print(f"Wrote plot: {output}")
    print(f"Wrote data: {csv_output}")


if __name__ == "__main__":
    main()
