#!/usr/bin/env python3
"""Create a consistent-frame MolmoAct2 dual-Panda LeRobot dataset.

The output preserves all source fields and adds canonical vectors whose EE poses
are recomputed from joints with one URDF/frame convention:
  observation.state = per arm: joints(7), gripper(1), ee_pos(3), ee_quat_wxyz(4)
  action            = per arm: ee_pos(3), ee_quat_wxyz(4), gripper(1)
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

from analyze_bimanual_lerobot_dataset import CAMERA_KEYS, analyze


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = REPO_ROOT / "datasets" / "panda_cup_task_bimanual_v3.0"
DEFAULT_OUTPUT = REPO_ROOT / "datasets" / "kitalr" / "panda_cup_task_bimanual_ee_consistent_v3"
DEFAULT_URDF = REPO_ROOT.parent / "imikit" / "assets" / "robot" / "panda" / "panda_arm_updated_ee.urdf"

STATE_SOURCE_KEYS = (
    "observation.proprio.left.joint_pos",
    "observation.proprio.left.gripper",
    "observation.proprio.right.joint_pos",
    "observation.proprio.right.gripper",
)
ACTION_SOURCE_KEYS = (
    "action.left.joint_pos",
    "action.left.gripper",
    "action.right.joint_pos",
    "action.right.gripper",
)


def _state_names(side: str) -> list[str]:
    return (
        [f"{side}_joint_{i}" for i in range(7)]
        + [f"{side}_gripper", f"{side}_ee_x", f"{side}_ee_y", f"{side}_ee_z"]
        + [f"{side}_ee_qw", f"{side}_ee_qx", f"{side}_ee_qy", f"{side}_ee_qz"]
    )


def _action_names(side: str) -> list[str]:
    return (
        [f"{side}_ee_x", f"{side}_ee_y", f"{side}_ee_z"]
        + [f"{side}_ee_qw", f"{side}_ee_qx", f"{side}_ee_qy", f"{side}_ee_qz"]
        + [f"{side}_gripper"]
    )


STATE_NAMES = _state_names("left") + _state_names("right")
ACTION_NAMES = _action_names("left") + _action_names("right")


def _parse_vector(value: str | None, default: tuple[float, float, float]) -> np.ndarray:
    if not value:
        return np.asarray(default, dtype=np.float64)
    return np.asarray([float(part) for part in value.split()], dtype=np.float64)


def _rpy_matrix(rpy: np.ndarray) -> np.ndarray:
    roll, pitch, yaw = rpy
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.asarray(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def _axis_angle_matrices(axis: np.ndarray, angles: np.ndarray) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    skew = np.asarray([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    outer = np.outer(axis, axis)
    identity = np.eye(3)
    cosine = np.cos(angles)[:, None, None]
    sine = np.sin(angles)[:, None, None]
    return cosine * identity + sine * skew + (1.0 - cosine) * outer


def _matrices_to_quat_wxyz(rotations: np.ndarray) -> np.ndarray:
    quaternions = np.empty((len(rotations), 4), dtype=np.float64)
    for index, rotation in enumerate(rotations):
        trace = float(np.trace(rotation))
        if trace > 0.0:
            scale = math.sqrt(trace + 1.0) * 2.0
            quat = [0.25 * scale, (rotation[2, 1] - rotation[1, 2]) / scale,
                    (rotation[0, 2] - rotation[2, 0]) / scale, (rotation[1, 0] - rotation[0, 1]) / scale]
        else:
            diagonal = np.diag(rotation)
            axis = int(np.argmax(diagonal))
            if axis == 0:
                scale = math.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2.0
                quat = [(rotation[2, 1] - rotation[1, 2]) / scale, 0.25 * scale,
                        (rotation[0, 1] + rotation[1, 0]) / scale, (rotation[0, 2] + rotation[2, 0]) / scale]
            elif axis == 1:
                scale = math.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2.0
                quat = [(rotation[0, 2] - rotation[2, 0]) / scale,
                        (rotation[0, 1] + rotation[1, 0]) / scale, 0.25 * scale,
                        (rotation[1, 2] + rotation[2, 1]) / scale]
            else:
                scale = math.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2.0
                quat = [(rotation[1, 0] - rotation[0, 1]) / scale,
                        (rotation[0, 2] + rotation[2, 0]) / scale,
                        (rotation[1, 2] + rotation[2, 1]) / scale, 0.25 * scale]
        quaternions[index] = quat
    quaternions /= np.linalg.norm(quaternions, axis=1, keepdims=True)
    quaternions = np.where(quaternions[:, :1] < 0.0, -quaternions, quaternions)
    return quaternions.astype(np.float32)


class PandaForwardKinematics:
    """Minimal URDF FK for the serial chain ending at panda_link8."""

    def __init__(self, urdf_path: Path, target_link: str = "panda_link8"):
        if not urdf_path.is_file():
            raise ValueError(f"Missing Panda URDF: {urdf_path}")
        root = ET.parse(urdf_path).getroot()
        joints_by_child: dict[str, dict[str, Any]] = {}
        for joint in root.findall("joint"):
            child = joint.find("child")
            parent = joint.find("parent")
            if child is None or parent is None:
                continue
            origin = joint.find("origin")
            axis = joint.find("axis")
            joints_by_child[child.attrib["link"]] = {
                "type": joint.attrib.get("type", "fixed"),
                "parent": parent.attrib["link"],
                "xyz": _parse_vector(None if origin is None else origin.attrib.get("xyz"), (0.0, 0.0, 0.0)),
                "rpy": _parse_vector(None if origin is None else origin.attrib.get("rpy"), (0.0, 0.0, 0.0)),
                "axis": _parse_vector(None if axis is None else axis.attrib.get("xyz"), (1.0, 0.0, 0.0)),
            }
        chain = []
        link = target_link
        while link in joints_by_child:
            joint = joints_by_child[link]
            chain.append(joint)
            link = joint["parent"]
        self.chain = list(reversed(chain))
        if sum(joint["type"] in {"revolute", "continuous"} for joint in self.chain) != 7:
            raise ValueError(f"Expected seven revolute joints in chain to {target_link}")

    def compute(self, joint_positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        joints = np.asarray(joint_positions, dtype=np.float64)
        if joints.ndim != 2 or joints.shape[1] != 7:
            raise ValueError(f"Expected joint array [N, 7], got {joints.shape}")
        transforms = np.broadcast_to(np.eye(4), (len(joints), 4, 4)).copy()
        joint_index = 0
        for joint in self.chain:
            origin = np.eye(4)
            origin[:3, :3] = _rpy_matrix(joint["rpy"])
            origin[:3, 3] = joint["xyz"]
            transforms = transforms @ origin
            if joint["type"] in {"revolute", "continuous"}:
                motion = np.broadcast_to(np.eye(4), (len(joints), 4, 4)).copy()
                motion[:, :3, :3] = _axis_angle_matrices(joint["axis"], joints[:, joint_index])
                transforms = transforms @ motion
                joint_index += 1
        return transforms[:, :3, 3].astype(np.float32), _matrices_to_quat_wxyz(transforms[:, :3, :3])


def _require_pandas() -> Any:
    try:
        import pandas as pd
    except ModuleNotFoundError as exc:
        raise SystemExit("Missing pandas/pyarrow. Run this in the GPU training environment after installing experiments dependencies.") from exc
    return pd


def _stack(df: Any, key: str) -> np.ndarray:
    return np.stack([np.asarray(value, dtype=np.float32).reshape(-1) for value in df[key]], axis=0)


def _concat(df: Any, keys: tuple[str, ...]) -> np.ndarray:
    return np.concatenate([_stack(df, key) for key in keys], axis=1).astype(np.float32)


def _stats(values: np.ndarray, names: list[str]) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float64)
    return {
        "min": values.min(0).tolist(), "max": values.max(0).tolist(),
        "mean": values.mean(0).tolist(), "std": values.std(0).tolist(),
        "q01": np.quantile(values, .01, axis=0).tolist(), "q10": np.quantile(values, .10, axis=0).tolist(),
        "q50": np.quantile(values, .50, axis=0).tolist(), "q90": np.quantile(values, .90, axis=0).tolist(),
        "q99": np.quantile(values, .99, axis=0).tolist(), "count": int(values.shape[0]), "names": names,
    }


def prepare(
    source: Path,
    output: Path,
    *,
    overwrite: bool,
    symlink_videos: bool,
    urdf_path: Path = DEFAULT_URDF,
) -> int:
    report = analyze(source)
    if report["issues"]:
        raise SystemExit("Source validation failed:\n- " + "\n- ".join(report["issues"]))
    pd = _require_pandas()
    fk = PandaForwardKinematics(urdf_path)
    if output.exists():
        if not overwrite:
            raise SystemExit(f"Output already exists: {output}. Pass --overwrite to replace it.")
        shutil.rmtree(output)
    ignored = [".cache"] + (["videos"] if symlink_videos else [])
    shutil.copytree(source, output, ignore=shutil.ignore_patterns(*ignored))
    if symlink_videos:
        (output / "videos").symlink_to(source.resolve() / "videos", target_is_directory=True)

    state_chunks: list[np.ndarray] = []
    action_chunks: list[np.ndarray] = []
    rows = 0
    for path in sorted((output / "data").glob("*/*.parquet")):
        df = pd.read_parquet(path)
        state_parts_for_row: list[np.ndarray] = []
        action_parts_for_row: list[np.ndarray] = []
        for side in ("left", "right"):
            state_joints = _stack(df, f"observation.proprio.{side}.joint_pos")
            state_gripper = _stack(df, f"observation.proprio.{side}.gripper")
            action_joints = _stack(df, f"action.{side}.joint_pos")
            action_gripper = _stack(df, f"action.{side}.gripper")
            state_ee_pos, state_ee_rot = fk.compute(state_joints)
            action_ee_pos, action_ee_rot = fk.compute(action_joints)
            state_parts_for_row.append(np.concatenate([state_joints, state_gripper, state_ee_pos, state_ee_rot], axis=1))
            action_parts_for_row.append(np.concatenate([action_ee_pos, action_ee_rot, action_gripper], axis=1))
        state = np.concatenate(state_parts_for_row, axis=1).astype(np.float32)
        action = np.concatenate(action_parts_for_row, axis=1).astype(np.float32)
        if state.shape[1] != 30 or action.shape[1] != 16:
            raise SystemExit(f"Unexpected dimensions in {path}: state={state.shape}, action={action.shape}")
        df["observation.state"] = list(state)
        df["action"] = list(action)
        df.to_parquet(path, index=False)
        state_chunks.append(state); action_chunks.append(action); rows += len(df)

    info_path, stats_path = output / "meta/info.json", output / "meta/stats.json"
    info = json.loads(info_path.read_text())
    info["robot_type"] = "bimanual_franka_panda"
    info["features"]["observation.state"] = {"dtype": "float32", "shape": [30], "names": STATE_NAMES}
    info["features"]["action"] = {"dtype": "float32", "shape": [16], "names": ACTION_NAMES}
    info_path.write_text(json.dumps(info, indent=4) + "\n")
    stats = json.loads(stats_path.read_text())
    stats["observation.state"] = _stats(np.concatenate(state_chunks), STATE_NAMES)
    stats["action"] = _stats(np.concatenate(action_chunks), ACTION_NAMES)
    stats_path.write_text(json.dumps(stats, indent=4) + "\n")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--copy-videos", action="store_true", help="Copy videos instead of symlinking them.")
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF, help="URDF used for both state and action FK.")
    args = parser.parse_args()
    rows = prepare(
        args.source.resolve(),
        args.output.resolve(),
        overwrite=args.overwrite,
        symlink_videos=not args.copy_videos,
        urdf_path=args.urdf.resolve(),
    )
    print(f"Prepared {rows} rows at {args.output.resolve()}")
    print(f"Selected cameras: {', '.join(CAMERA_KEYS)}")


if __name__ == "__main__":
    main()
