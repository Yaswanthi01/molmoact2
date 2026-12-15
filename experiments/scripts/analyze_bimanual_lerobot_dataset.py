#!/usr/bin/env python3
"""Analyze a LeRobot v3 dataset for MolmoAct2 bimanual compatibility.

This script intentionally needs only the Python standard library. It validates
metadata and file presence on development machines where the CUDA training
environment cannot be installed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_DATASET = Path("datasets/panda_cup_task_bimanual_v3.0")
STATE_KEYS = (
    "observation.proprio.left.joint_pos",
    "observation.proprio.left.gripper",
    "observation.proprio.left.ee_pos",
    "observation.proprio.left.ee_rot",
    "observation.proprio.right.joint_pos",
    "observation.proprio.right.gripper",
    "observation.proprio.right.ee_pos",
    "observation.proprio.right.ee_rot",
)
ACTION_KEYS = (
    "action.left.ee_pos",
    "action.left.ee_rot",
    "action.left.gripper",
    "action.right.ee_pos",
    "action.right.ee_rot",
    "action.right.gripper",
)
FK_SOURCE_KEYS = (
    "action.left.joint_pos",
    "action.right.joint_pos",
)
CAMERA_KEYS = (
    "observation.images.main.left",
    "observation.images.left.gripper.rgb",
    "observation.images.right.gripper.rgb",
)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _feature_dim(features: dict[str, Any], keys: tuple[str, ...]) -> int:
    return sum(int(features[key]["shape"][0]) for key in keys if key in features)


def analyze(root: Path) -> dict[str, Any]:
    info_path = root / "meta" / "info.json"
    stats_path = root / "meta" / "stats.json"
    if not info_path.is_file():
        raise ValueError(f"Missing LeRobot metadata: {info_path}")
    info = _load_json(info_path)
    features = info.get("features", {})
    required = (*STATE_KEYS, *ACTION_KEYS, *FK_SOURCE_KEYS, *CAMERA_KEYS)
    missing = [key for key in required if key not in features]
    parquet_files = sorted((root / "data").glob("*/*.parquet"))
    video_counts = {
        key: len(list((root / "videos" / key).glob("*/*.mp4"))) for key in CAMERA_KEYS
    }
    state_dim = _feature_dim(features, STATE_KEYS)
    action_dim = _feature_dim(features, ACTION_KEYS)
    canonical = "observation.state" in features and "action" in features
    issues: list[str] = []
    if info.get("codebase_version") != "v3.0":
        issues.append(f"Expected codebase_version v3.0, got {info.get('codebase_version')!r}")
    if missing:
        issues.append(f"Missing required features: {missing}")
    if not parquet_files:
        issues.append("No parquet files found")
    for key, count in video_counts.items():
        if count == 0:
            issues.append(f"No video files found for {key}")
    if state_dim != 30:
        issues.append(f"Expected 30-D dual-Panda state, got {state_dim}")
    if action_dim != 16:
        issues.append(f"Expected 16-D dual-Panda EE action, got {action_dim}")
    if canonical:
        canonical_state_shape = features["observation.state"].get("shape")
        canonical_action_shape = features["action"].get("shape")
        if canonical_state_shape != [30]:
            issues.append(f"Expected canonical observation.state shape [30], got {canonical_state_shape}")
        if canonical_action_shape != [16]:
            issues.append(f"Expected canonical action shape [16], got {canonical_action_shape}")
    if not stats_path.is_file():
        issues.append("Missing meta/stats.json")
    return {
        "root": str(root),
        "codebase_version": info.get("codebase_version"),
        "episodes": info.get("total_episodes"),
        "frames": info.get("total_frames"),
        "fps": info.get("fps"),
        "parquet_files": len(parquet_files),
        "video_files_by_selected_camera": video_counts,
        "state_keys": list(STATE_KEYS),
        "state_dim": state_dim,
        "action_keys": list(ACTION_KEYS),
        "action_dim": action_dim,
        "camera_keys": list(CAMERA_KEYS),
        "canonical_fields_present": canonical,
        "needs_canonicalization": not canonical,
        "compatible_after_canonicalization": not issues,
        "issues": issues,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    args = parser.parse_args()
    report = analyze(args.dataset.expanduser().resolve())
    if args.json:
        print(json.dumps(report, indent=2))
        if report["issues"]:
            raise SystemExit(1)
        return
    print(f"Dataset: {report['root']}")
    print(f"LeRobot: {report['codebase_version']} | episodes={report['episodes']} | frames={report['frames']} | fps={report['fps']}")
    print(f"State:  {report['state_dim']}D from {len(report['state_keys'])} fields")
    print(f"Action: {report['action_dim']}D from {len(report['action_keys'])} fields")
    print(f"Selected cameras: {', '.join(report['camera_keys'])}")
    print(f"Canonical observation.state/action present: {report['canonical_fields_present']}")
    if report["issues"]:
        print("Issues:")
        for issue in report["issues"]:
            print(f"  - {issue}")
        raise SystemExit(1)
    else:
        print("Result: source schema is valid and can be canonicalized for MolmoAct2.")


if __name__ == "__main__":
    main()
